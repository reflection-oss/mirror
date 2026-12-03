use std::io;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rustls::pki_types::ServerName;
use rustls::{ClientConfig, RootCertStore};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore};
use tokio::task::{JoinHandle, JoinSet};
use tokio_rustls::TlsConnector;

use super::write_java_truststore;
use crate::loopback_listener::loopback_listener;
use mirror_sandbox::{EgressProxyConfig, MAX_EGRESS_IDENTITY_BYTES};

pub struct EgressConnector {
    address: SocketAddr,
    java_truststore: PathBuf,
    identity: watch::Sender<Option<Arc<ExecutionToken>>>,
    task: JoinHandle<()>,
}

struct ExecutionToken {
    value: String,
    expires_at: u64,
}

const MAX_HEADER_BYTES: usize = 16 * 1024;
const PROXY_VARIABLES: [&str; 6] = [
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "ALL_PROXY",
    "all_proxy",
];
const LOCAL_VARIABLES: [&str; 4] = [
    "GRPC_PROXY_EXP",
    "NO_PROXY",
    "no_proxy",
    "JAVA_TOOL_OPTIONS",
];
const LOOPBACK: &str = "127.0.0.1,localhost";
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_REFUSAL_BODY_BYTES: usize = 1024;
const REFUSAL_HEADER: &str = "mirror-egress-refusal";

#[derive(Clone, Copy, Debug)]
struct ConnectionLimits {
    open: usize,
    waiting: usize,
    wait: Duration,
}

const CONNECTION_LIMITS: ConnectionLimits = ConnectionLimits {
    open: 64,
    waiting: 256,
    wait: Duration::from_secs(30),
};

#[derive(Debug, PartialEq, Eq)]
enum Refusal {
    HttpsOnly,
    NoIdentity,
    ConnectionLimit(usize),
    Unreachable,
    Gateway {
        status: u16,
        code: String,
        body: Vec<u8>,
    },
}

impl EgressConnector {
    pub async fn start(config: EgressProxyConfig, java_truststore: &Path) -> io::Result<Self> {
        Self::start_with_limits(config, java_truststore, CONNECTION_LIMITS).await
    }

    async fn start_with_limits(
        config: EgressProxyConfig,
        java_truststore: &Path,
        limits: ConnectionLimits,
    ) -> io::Result<Self> {
        let proxy_port = u16::try_from(config.port).map_err(|_| invalid_config())?;
        let local_port = u16::try_from(config.local_proxy_port).map_err(|_| invalid_config())?;
        if !valid_host(&config.host)
            || config.port == 0
            || local_port == 0
            || config.ca_pem.len() > 64 * 1024
        {
            return Err(invalid_config());
        }
        let name = ServerName::try_from(config.host.clone()).map_err(|_| invalid_config())?;
        let certificates = rustls_pemfile::certs(&mut config.ca_pem.as_bytes())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| invalid_config())?;
        let mut roots = RootCertStore::empty();
        for cert in &certificates {
            roots.add(cert.clone()).map_err(|_| invalid_config())?;
        }
        if roots.is_empty() {
            return Err(invalid_config());
        }
        write_java_truststore(java_truststore, &certificates)?;
        let tls = TlsConnector::from(Arc::new(
            ClientConfig::builder()
                .with_root_certificates(roots)
                .with_no_client_auth(),
        ));
        let listener =
            loopback_listener(SocketAddr::from((Ipv4Addr::LOCALHOST, local_port))).await?;
        let address = listener.local_addr()?;
        let (identity, latest) = watch::channel(None);
        let task = tokio::spawn(async move {
            let mut connections = JoinSet::new();
            let tunnels = Arc::new(Semaphore::new(limits.open));
            let waiting = Arc::new(Semaphore::new(limits.waiting));
            loop {
                tokio::select! {
                    connection = listener.accept() => {
                        let Ok((mut client, _)) = connection else { break };
                        let Ok(place) = waiting.clone().try_acquire_owned() else {
                            refuse_at_once(client, &Refusal::ConnectionLimit(limits.open));
                            continue;
                        };
                        let tunnels = tunnels.clone();
                        let latest = latest.clone();
                        let tls = tls.clone();
                        let name = name.clone();
                        let host = config.host.clone();
                        connections.spawn(async move {
                            let Some((target, _tunnel)) =
                                admit(&mut client, place, tunnels, limits).await
                            else {
                                return;
                            };
                            let token = latest.borrow().clone();
                            let _ =
                                relay(client, &target, token, tls, name, &host, proxy_port).await;
                        });
                    }
                    _ = connections.join_next(), if !connections.is_empty() => {}
                }
            }
        });
        Ok(Self {
            address,
            java_truststore: java_truststore.to_path_buf(),
            identity,
            task,
        })
    }

    pub fn install(&self, expires_at: u64, bytes: &[u8]) -> bool {
        if bytes.is_empty()
            || bytes.len() > MAX_EGRESS_IDENTITY_BYTES
            || !bytes
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
            || remaining(expires_at).is_none_or(|lifetime| lifetime > Duration::from_mins(1))
        {
            return false;
        }
        let Ok(value) = String::from_utf8(bytes.to_vec()) else {
            return false;
        };
        self.identity
            .send_replace(Some(Arc::new(ExecutionToken { value, expires_at })));
        true
    }

    pub fn revoke(&self) {
        self.identity.send_replace(None);
        self.task.abort();
    }

    pub fn environment(&self) -> impl Iterator<Item = (&'static str, String)> {
        let proxy = format!("http://{}", self.address);
        let host = self.address.ip();
        let port = self.address.port();
        PROXY_VARIABLES
            .into_iter()
            .map(move |key| (key, proxy.clone()))
            .chain([
                ("GRPC_PROXY_EXP", self.address.to_string()),
                ("NO_PROXY", LOOPBACK.to_owned()),
                ("no_proxy", LOOPBACK.to_owned()),
                (
                    "JAVA_TOOL_OPTIONS",
                    format!(
                        "-Dhttp.proxyHost={host} -Dhttp.proxyPort={port} -Dhttps.proxyHost={host} \
                     -Dhttps.proxyPort={port} -Djavax.net.ssl.trustStore={}",
                        self.java_truststore.display()
                    ),
                ),
            ])
    }
}

pub(crate) fn sets_variable(name: &str) -> bool {
    PROXY_VARIABLES.contains(&name) || LOCAL_VARIABLES.contains(&name)
}

impl Drop for EgressConnector {
    fn drop(&mut self) {
        self.revoke();
    }
}

async fn admit(
    client: &mut TcpStream,
    place: OwnedSemaphorePermit,
    tunnels: Arc<Semaphore>,
    limits: ConnectionLimits,
) -> Option<(String, OwnedSemaphorePermit)> {
    let header = tokio::time::timeout(HANDSHAKE_TIMEOUT, read_header(client)).await;
    let Some(target) = header
        .ok()
        .and_then(Result::ok)
        .and_then(|header| connect_target(&header).map(str::to_owned))
    else {
        refuse(client, &Refusal::HttpsOnly).await;
        return None;
    };
    let Ok(Ok(tunnel)) = tokio::time::timeout(limits.wait, tunnels.acquire_owned()).await else {
        refuse(client, &Refusal::ConnectionLimit(limits.open)).await;
        return None;
    };
    drop(place);
    Some((target, tunnel))
}

async fn relay(
    mut client: TcpStream,
    target: &str,
    token: Option<Arc<ExecutionToken>>,
    tls: TlsConnector,
    name: ServerName<'static>,
    proxy_host: &str,
    proxy_port: u16,
) -> io::Result<()> {
    let handshake = async {
        let token = token
            .filter(|token| remaining(token.expires_at).is_some())
            .ok_or(Refusal::NoIdentity)?;
        let socket = TcpStream::connect((proxy_host, proxy_port))
            .await
            .map_err(|_| Refusal::Unreachable)?;
        let mut upstream = tls
            .connect(name, socket)
            .await
            .map_err(|_| Refusal::Unreachable)?;
        remaining(token.expires_at).ok_or(Refusal::NoIdentity)?;
        let request = format!(
            "CONNECT {target} HTTP/1.1\r\nHost: {target}\r\nProxy-Authorization: Bearer {}\r\n\r\n",
            token.value,
        );
        upstream
            .write_all(request.as_bytes())
            .await
            .map_err(|_| Refusal::Unreachable)?;
        let response = read_header(&mut upstream)
            .await
            .map_err(|_| Refusal::Unreachable)?;
        if !response.starts_with(b"HTTP/1.1 200 ") && !response.starts_with(b"HTTP/1.0 200 ") {
            return Err(gateway_refusal(&response, &mut upstream).await);
        }
        Ok(upstream)
    };
    let mut upstream = match tokio::time::timeout(HANDSHAKE_TIMEOUT, handshake).await {
        Ok(Ok(upstream)) => upstream,
        Ok(Err(refusal)) => {
            refuse(&mut client, &refusal).await;
            return Err(invalid_request());
        }
        Err(_) => {
            refuse(&mut client, &Refusal::Unreachable).await;
            return Err(invalid_request());
        }
    };
    client
        .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        .await?;
    let _ = tokio::time::timeout(
        Duration::from_hours(6),
        tokio::io::copy_bidirectional(&mut client, &mut upstream),
    )
    .await;
    Ok(())
}

fn refuse_at_once(client: TcpStream, refusal: &Refusal) {
    if let Ok(mut client) = client.into_std() {
        let mut request = [0; MAX_HEADER_BYTES];
        let _ = io::Read::read(&mut client, &mut request);
        let _ = io::Write::write(&mut client, &refusal.response());
    }
}

async fn refuse(client: &mut TcpStream, refusal: &Refusal) {
    let _ = tokio::time::timeout(HANDSHAKE_TIMEOUT, client.write_all(&refusal.response())).await;
}

async fn gateway_refusal(response: &[u8], upstream: &mut (impl AsyncRead + Unpin)) -> Refusal {
    let text = String::from_utf8_lossy(response);
    let mut lines = text.split("\r\n");
    let status = lines
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .filter(|code| (400..600).contains(code))
        .unwrap_or(502);
    let mut code = None;
    let mut length = 0;
    for (key, value) in lines.filter_map(|line| line.split_once(':')) {
        let value = value.trim();
        if key.eq_ignore_ascii_case(REFUSAL_HEADER) && refusal_code(value) {
            code = Some(value.to_owned());
        } else if key.eq_ignore_ascii_case("content-length") {
            length = value.parse::<usize>().unwrap_or(0);
        }
    }
    let mut body = vec![0; length.min(MAX_REFUSAL_BODY_BYTES)];
    if upstream.read_exact(&mut body).await.is_err() {
        body.clear();
    }
    body.retain(|byte| byte.is_ascii_graphic() || matches!(byte, b' ' | b'\n'));
    Refusal::Gateway {
        status,
        code: code.unwrap_or_else(|| "gateway_refused".to_owned()),
        body,
    }
}

fn refusal_code(value: &str) -> bool {
    (1..=64).contains(&value.len())
        && value
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
}

impl Refusal {
    fn status(&self) -> u16 {
        match self {
            Self::HttpsOnly | Self::NoIdentity => 403,
            Self::ConnectionLimit(_) => 503,
            Self::Unreachable => 502,
            Self::Gateway { status, .. } => *status,
        }
    }

    fn code(&self) -> &str {
        match self {
            Self::HttpsOnly => "https_only",
            Self::NoIdentity => "identity_invalid",
            Self::ConnectionLimit(_) => "connection_limit",
            Self::Unreachable => "egress_unreachable",
            Self::Gateway { code, .. } => code,
        }
    }

    fn body(&self) -> Vec<u8> {
        let reason = match self {
            Self::HttpsOnly => {
                "this sandbox reaches the network only through an HTTPS CONNECT to port 443"
                    .to_owned()
            }
            Self::NoIdentity => {
                "the network is reachable only while a tool command runs, and no running \
                 command holds a live egress identity"
                    .to_owned()
            }
            Self::ConnectionLimit(open) => format!(
                "{open} connections are already open in this sandbox; close some or lower the \
                 client's parallelism, then retry"
            ),
            Self::Unreachable => "the Mirror egress gateway did not answer; retry".to_owned(),
            Self::Gateway { body, .. } if !body.is_empty() => return body.clone(),
            Self::Gateway { status, .. } => {
                format!("the Mirror egress gateway refused the connection with status {status}")
            }
        };
        format!("sandbox egress denied ({}): {reason}\n", self.code()).into_bytes()
    }

    fn response(&self) -> Vec<u8> {
        let body = self.body();
        let code = self.code();
        let retry = if matches!(self, Self::ConnectionLimit(_)) {
            "Retry-After: 1\r\n"
        } else {
            ""
        };
        let mut response = format!(
            "HTTP/1.1 {} Mirror egress: {code}\r\nContent-Type: text/plain\r\n\
             Content-Length: {}\r\n{REFUSAL_HEADER}: {code}\r\n{retry}Connection: close\r\n\r\n",
            self.status(),
            body.len(),
        )
        .into_bytes();
        response.extend_from_slice(&body);
        response
    }
}

async fn read_header(reader: &mut (impl AsyncRead + Unpin)) -> io::Result<Vec<u8>> {
    let mut header = Vec::new();
    while header.len() < MAX_HEADER_BYTES {
        header.push(reader.read_u8().await?);
        if header.ends_with(b"\r\n\r\n") {
            return Ok(header);
        }
    }
    Err(invalid_request())
}

fn connect_target(header: &[u8]) -> Option<&str> {
    let text = std::str::from_utf8(header).ok()?;
    let mut lines = text.split("\r\n");
    let line = lines.next()?;
    let target = line.strip_prefix("CONNECT ")?.strip_suffix(" HTTP/1.1")?;
    let (host, port) = target.rsplit_once(':')?;
    if !valid_host(host) || port != "443" {
        return None;
    }
    for line in lines.take_while(|line| !line.is_empty()) {
        let (key, value) = line.split_once(':')?;
        if key.is_empty()
            || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            || value.bytes().any(|b| b.is_ascii_control() && b != b'\t')
            || key.eq_ignore_ascii_case("transfer-encoding")
            || (key.eq_ignore_ascii_case("content-length") && value.trim() != "0")
            || (key.eq_ignore_ascii_case("host") && ![target, host].contains(&value.trim()))
        {
            return None;
        }
    }
    Some(target)
}

fn valid_host(host: &str) -> bool {
    !host.is_empty()
        && host.len() <= 253
        && host.split('.').all(|label| {
            !label.is_empty()
                && label.len() <= 63
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        })
}

fn remaining(expires_at: u64) -> Option<Duration> {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).ok()?;
    Duration::from_secs(expires_at)
        .checked_sub(now)
        .filter(|remaining| !remaining.is_zero())
}

fn invalid_config() -> io::Error {
    io::Error::other("invalid sandbox egress transport configuration")
}
fn invalid_request() -> io::Error {
    io::Error::other("sandbox egress connection denied")
}

#[cfg(test)]
#[path = "egress_connector_tests.rs"]
mod tests;
