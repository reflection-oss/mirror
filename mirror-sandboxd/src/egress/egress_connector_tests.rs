use assert_matches::assert_matches;
use pretty_assertions::assert_eq;
use rustls::pki_types::PrivatePkcs8KeyDer;
use rustls::ServerConfig;
use std::process::Command;
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;

use super::*;

fn proxy() -> (EgressProxyConfig, TlsAcceptor) {
    let key =
        rcgen::generate_simple_self_signed(vec!["localhost".into()]).expect("fixture certificate");
    let server = ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(
            vec![key.cert.der().clone()],
            PrivatePkcs8KeyDer::from(key.key_pair.serialize_der()).into(),
        )
        .expect("TLS server");
    (
        EgressProxyConfig {
            host: "localhost".into(),
            port: 443,
            ca_pem: key.cert.pem(),
            profiles: Vec::new(),
            local_proxy_port: u32::from(free_port()),
        },
        TlsAcceptor::from(Arc::new(server)),
    )
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .expect("probe port")
        .local_addr()
        .expect("probe address")
        .port()
}

fn expiry(seconds: u64) -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_secs()
        + seconds
}

#[test]
fn only_bounded_https_connect_requests_are_accepted() {
    assert_eq!(
        connect_target(b"CONNECT api.github.com:443 HTTP/1.1\r\nHost: api.github.com:443\r\n\r\n"),
        Some("api.github.com:443")
    );
    assert_eq!(
        connect_target(
            b"CONNECT bcr.bazel.build:443 HTTP/1.1\r\nUser-Agent: Java/21\r\nHost: bcr.bazel.build\r\n\r\n"
        ),
        Some("bcr.bazel.build:443")
    );
    for request in [
        "GET http://example.com HTTP/1.1\r\n\r\n",
        "CONNECT example.com:80 HTTP/1.1\r\n\r\n",
        "CONNECT user@example.com:443 HTTP/1.1\r\n\r\n",
        "CONNECT example.com:443 HTTP/1.1\r\nHost: other.com:443\r\n\r\n",
        "CONNECT example.com:443 HTTP/1.1\r\nContent-Length: 9\r\n\r\n",
        "CONNECT example.com:443 HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",
    ] {
        assert!(connect_target(request.as_bytes()).is_none(), "{request}");
    }
}

#[tokio::test]
async fn current_token_is_sent_only_inside_tls_and_never_in_child_environment() {
    let (mut config, acceptor) = proxy();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("proxy listener");
    config.port = u32::from(listener.local_addr().expect("proxy port").port());
    let server = tokio::spawn(async move {
        let mut seen = Vec::new();
        for _ in 0..2 {
            let (socket, _) = listener.accept().await.expect("connection");
            let mut tls = acceptor
                .accept(socket)
                .await
                .expect("protected outer transport");
            seen.push(
                String::from_utf8(read_header(&mut tls).await.expect("CONNECT")).expect("UTF-8"),
            );
            tls.write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                .await
                .expect("connected");
            let mut bytes = [0; 4];
            tls.read_exact(&mut bytes)
                .await
                .expect("forwarded application bytes");
            assert_eq!(&bytes, b"ping");
            tls.write_all(b"pong").await.expect("reply");
        }
        seen
    });
    let truststore = tempfile::tempdir().expect("truststore directory");
    let connector = EgressConnector::start(config, &truststore.path().join("truststore.jks"))
        .await
        .expect("connector");
    assert!(truststore.path().join("truststore.jks").is_file());
    let address = connector.address;
    for token in ["mse4.first.signature", "mse4.second.signature"] {
        assert!(connector.install(expiry(30), token.as_bytes()));
        let mut command = Command::new("sh");
        command.envs(connector.environment());
        let env: Vec<_> = command
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|v| v.to_string_lossy().into_owned()),
                )
            })
            .collect();
        assert!(env
            .iter()
            .all(|(_, value)| !value.as_deref().unwrap_or_default().contains(token)));
        assert!(env.iter().any(|(key, value)| key == "HTTPS_PROXY"
            && value.as_deref() == Some(&format!("http://{address}"))));
        assert!(env.iter().any(|(key, value)| key == "GRPC_PROXY_EXP"
            && value.as_deref() == Some(&address.to_string())));
        let mut client = TcpStream::connect(address).await.expect("local proxy");
        client
            .write_all(
                b"CONNECT api.github.com:443 HTTP/1.1\r\nProxy-Authorization: attacker\r\n\r\n",
            )
            .await
            .expect("client CONNECT");
        assert!(read_header(&mut client)
            .await
            .expect("response")
            .starts_with(b"HTTP/1.1 200"));
        client.write_all(b"ping").await.expect("request bytes");
        let mut response = [0; 4];
        client
            .read_exact(&mut response)
            .await
            .expect("upstream bytes");
        assert_eq!(&response, b"pong");
    }
    let seen = server.await.expect("proxy server");
    assert!(seen[0].contains("Bearer mse4.first.signature"));
    assert!(seen[1].contains("Bearer mse4.second.signature"));
    assert!(seen.iter().all(|request| !request.contains("attacker")));
    drop(connector);
    tokio::time::timeout(Duration::from_secs(1), async {
        while TcpStream::connect(address).await.is_ok() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("aborted listener closes");
}

#[tokio::test]
async fn child_environment_holds_only_local_proxy_settings() {
    let (config, _) = proxy();
    let directory = tempfile::tempdir().expect("truststore directory");
    let truststore = directory.path().join("truststore.jks");
    let connector = EgressConnector::start(config, &truststore)
        .await
        .expect("connector");
    assert!(connector.install(expiry(30), b"mse4.secret.signature"));
    let mut command = Command::new("sh");
    command.envs(connector.environment());
    let environment: std::collections::BTreeMap<String, String> = command
        .get_envs()
        .map(|(key, value)| {
            (
                key.to_string_lossy().into_owned(),
                value.unwrap_or_default().to_string_lossy().into_owned(),
            )
        })
        .collect();
    let address = connector.address;
    let proxy = format!("http://{address}");
    let port = address.port();
    assert_eq!(
        environment,
        std::collections::BTreeMap::from([
            ("ALL_PROXY".to_string(), proxy.clone()),
            ("GRPC_PROXY_EXP".to_string(), address.to_string()),
            ("HTTPS_PROXY".to_string(), proxy.clone()),
            ("HTTP_PROXY".to_string(), proxy.clone()),
            (
                "JAVA_TOOL_OPTIONS".to_string(),
                format!(
                    "-Dhttp.proxyHost=127.0.0.1 -Dhttp.proxyPort={port} \
                     -Dhttps.proxyHost=127.0.0.1 -Dhttps.proxyPort={port} \
                     -Djavax.net.ssl.trustStore={}",
                    truststore.display()
                )
            ),
            ("NO_PROXY".to_string(), "127.0.0.1,localhost".to_string()),
            ("all_proxy".to_string(), proxy.clone()),
            ("http_proxy".to_string(), proxy.clone()),
            ("https_proxy".to_string(), proxy),
            ("no_proxy".to_string(), "127.0.0.1,localhost".to_string()),
        ])
    );
}

#[tokio::test]
async fn expired_unbounded_or_malformed_identity_cannot_be_installed() {
    let (config, _) = proxy();
    let truststore = tempfile::tempdir().expect("truststore directory");
    let connector = EgressConnector::start(config, &truststore.path().join("truststore.jks"))
        .await
        .expect("connector");
    assert!(!connector.install(1, b"mse4.token.signature"));
    assert!(!connector.install(expiry(120), b"mse4.token.signature"));
    assert!(!connector.install(expiry(30), b"token\r\ninjected"));
    assert!(connector.install(expiry(30), b"mse4.token.signature"));
}

#[tokio::test]
async fn untrusted_outer_tls_never_receives_a_bearer() {
    let (mut config, _) = proxy();
    let (_, wrong_acceptor) = proxy();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("listener");
    config.port = u32::from(listener.local_addr().expect("port").port());
    let server = tokio::spawn(async move {
        let (socket, _) = listener.accept().await.expect("connection");
        assert!(wrong_acceptor.accept(socket).await.is_err());
    });
    let truststore = tempfile::tempdir().expect("truststore directory");
    let connector = EgressConnector::start(config, &truststore.path().join("truststore.jks"))
        .await
        .expect("connector");
    assert!(connector.install(expiry(30), b"mse4.protected.signature"));
    let mut client = TcpStream::connect(connector.address).await.expect("client");
    client
        .write_all(b"CONNECT api.github.com:443 HTTP/1.1\r\n\r\n")
        .await
        .expect("CONNECT");
    assert!(read_header(&mut client)
        .await
        .expect("denial")
        .starts_with(b"HTTP/1.1 502 Mirror egress: egress_unreachable\r\n"));
    server.await.expect("TLS fixture");
}

async fn response(client: &mut TcpStream) -> (String, String) {
    let header = String::from_utf8(read_header(client).await.expect("response header"))
        .expect("UTF-8 header");
    let length = header
        .lines()
        .find_map(|line| line.strip_prefix("Content-Length: "))
        .map_or(0, |value| value.trim().parse::<usize>().expect("length"));
    let mut body = vec![0; length];
    client.read_exact(&mut body).await.expect("response body");
    (header, String::from_utf8(body).expect("UTF-8 body"))
}

async fn refusing_gateway(answer: &'static [u8]) -> (EgressConnector, tempfile::TempDir) {
    let (mut config, acceptor) = proxy();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("listener");
    config.port = u32::from(listener.local_addr().expect("port").port());
    tokio::spawn(async move {
        let (socket, _) = listener.accept().await.expect("connection");
        let mut tls = acceptor.accept(socket).await.expect("TLS");
        read_header(&mut tls).await.expect("CONNECT");
        tls.write_all(answer).await.expect("refusal");
    });
    let truststore = tempfile::tempdir().expect("truststore directory");
    let connector = EgressConnector::start(config, &truststore.path().join("truststore.jks"))
        .await
        .expect("connector");
    assert!(connector.install(expiry(30), b"mse4.protected.signature"));
    (connector, truststore)
}

#[tokio::test]
async fn a_gateway_refusal_reaches_the_client_with_its_code_and_reason() {
    let (connector, _truststore) = refusing_gateway(
        b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\n\
          mirror-egress-refusal: outside_cluster_policy\r\nContent-Length: 99\r\n\r\n\
          sandbox egress denied (outside_cluster_policy): the cluster egress policy does not \
          allow this host\n",
    )
    .await;
    let mut client = TcpStream::connect(connector.address).await.expect("client");
    client
        .write_all(b"CONNECT huggingface.co:443 HTTP/1.1\r\n\r\n")
        .await
        .expect("CONNECT");

    let (header, body) = response(&mut client).await;

    assert!(header.starts_with("HTTP/1.1 403 Mirror egress: outside_cluster_policy\r\n"));
    assert!(header.contains("\r\nmirror-egress-refusal: outside_cluster_policy\r\n"));
    assert_eq!(
        body,
        "sandbox egress denied (outside_cluster_policy): the cluster egress policy does not \
         allow this host\n"
    );
}

#[tokio::test]
async fn a_gateway_refusal_without_a_code_or_body_is_still_explained() {
    let (connector, _truststore) =
        refusing_gateway(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n").await;
    let mut client = TcpStream::connect(connector.address).await.expect("client");
    client
        .write_all(b"CONNECT api.github.com:443 HTTP/1.1\r\n\r\n")
        .await
        .expect("CONNECT");

    let (header, body) = response(&mut client).await;

    assert!(header.starts_with("HTTP/1.1 503 Mirror egress: gateway_refused\r\n"));
    assert_eq!(
        body,
        "sandbox egress denied (gateway_refused): the Mirror egress gateway refused the \
         connection with status 503\n"
    );
}

#[tokio::test]
async fn gateway_refusals_keep_only_a_bounded_printable_body_and_a_valid_status() {
    let mut body: &[u8] = b"denied\r\x1b[31m red";
    assert_eq!(
        gateway_refusal(
            b"HTTP/1.1 200x OK\r\nmirror-egress-refusal: Not A Code\r\nContent-Length: 16\r\n\r\n",
            &mut body,
        )
        .await,
        Refusal::Gateway {
            status: 502,
            code: "gateway_refused".into(),
            body: b"denied[31m red".to_vec(),
        }
    );
    let long = vec![b'x'; 4096];
    let mut body: &[u8] = &long;
    assert_matches!(
        gateway_refusal(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 4096\r\n\r\n", &mut body).await,
        Refusal::Gateway { status: 403, body, .. } if body.len() == MAX_REFUSAL_BODY_BYTES
    );
}

#[tokio::test]
async fn plain_http_and_other_ports_are_refused_without_reaching_the_gateway() {
    let (config, _) = proxy();
    let truststore = tempfile::tempdir().expect("truststore directory");
    let connector = EgressConnector::start(config, &truststore.path().join("truststore.jks"))
        .await
        .expect("connector");
    assert!(connector.install(expiry(30), b"mse4.protected.signature"));
    for request in [
        "GET http://deb.debian.org/debian/ HTTP/1.1\r\nHost: deb.debian.org\r\n\r\n",
        "CONNECT workspace.example.ts.net:8787 HTTP/1.1\r\n\r\n",
    ] {
        let mut client = TcpStream::connect(connector.address).await.expect("client");
        client.write_all(request.as_bytes()).await.expect("request");

        let (header, body) = response(&mut client).await;

        assert!(
            header.starts_with("HTTP/1.1 403 Mirror egress: https_only\r\n"),
            "{request}"
        );
        assert_eq!(
            body,
            "sandbox egress denied (https_only): this sandbox reaches the network only through \
             an HTTPS CONNECT to port 443\n"
        );
    }
}

#[tokio::test]
async fn a_connection_without_a_live_identity_is_refused_as_identity_invalid() {
    let (config, _) = proxy();
    let truststore = tempfile::tempdir().expect("truststore directory");
    let connector = EgressConnector::start(config, &truststore.path().join("truststore.jks"))
        .await
        .expect("connector");
    let mut client = TcpStream::connect(connector.address).await.expect("client");
    client
        .write_all(b"CONNECT storage.googleapis.com:443 HTTP/1.1\r\n\r\n")
        .await
        .expect("CONNECT");

    let (header, body) = response(&mut client).await;

    assert!(header.starts_with("HTTP/1.1 403 Mirror egress: identity_invalid\r\n"));
    assert_eq!(
        body,
        "sandbox egress denied (identity_invalid): the network is reachable only while a tool \
         command runs, and no running command holds a live egress identity\n"
    );
}

async fn held_tunnels(limits: ConnectionLimits) -> (EgressConnector, tempfile::TempDir) {
    let (mut config, acceptor) = proxy();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("listener");
    config.port = u32::from(listener.local_addr().expect("port").port());
    tokio::spawn(async move {
        loop {
            let (socket, _) = listener.accept().await.expect("connection");
            let acceptor = acceptor.clone();
            tokio::spawn(async move {
                let mut tls = acceptor.accept(socket).await.expect("TLS");
                read_header(&mut tls).await.expect("CONNECT");
                tls.write_all(b"HTTP/1.1 200 Connected\r\n\r\n")
                    .await
                    .expect("response");
                let mut byte = [0; 1];
                let _ = tls.read(&mut byte).await;
            });
        }
    });
    let truststore = tempfile::tempdir().expect("truststore directory");
    let connector = EgressConnector::start_with_limits(
        config,
        &truststore.path().join("truststore.jks"),
        limits,
    )
    .await
    .expect("connector");
    assert!(connector.install(expiry(30), b"mse4.protected.signature"));
    (connector, truststore)
}

async fn tunnel(connector: &EgressConnector) -> TcpStream {
    let mut client = TcpStream::connect(connector.address).await.expect("client");
    client
        .write_all(b"CONNECT storage.googleapis.com:443 HTTP/1.1\r\n\r\n")
        .await
        .expect("CONNECT");
    client
}

#[tokio::test]
async fn a_connection_past_the_waiting_connections_is_refused_at_once() {
    let (connector, _truststore) = held_tunnels(ConnectionLimits {
        open: 1,
        waiting: 1,
        wait: Duration::from_mins(1),
    })
    .await;
    let mut holder = tunnel(&connector).await;
    assert!(read_header(&mut holder)
        .await
        .expect("tunnel")
        .starts_with(b"HTTP/1.1 200"));
    let _waiter = tunnel(&connector).await;
    let mut extra = tunnel(&connector).await;

    let (header, body) = tokio::time::timeout(Duration::from_secs(5), response(&mut extra))
        .await
        .expect("refused without waiting");

    assert!(header.starts_with("HTTP/1.1 503 Mirror egress: connection_limit\r\n"));
    assert!(header.contains("\r\nRetry-After: 1\r\n"));
    assert_eq!(
        body,
        "sandbox egress denied (connection_limit): 1 connections are already open in this \
         sandbox; close some or lower the client's parallelism, then retry\n"
    );
}

#[tokio::test]
async fn a_connection_over_the_limit_waits_then_gets_a_retryable_refusal() {
    let (connector, _truststore) = held_tunnels(ConnectionLimits {
        open: 1,
        waiting: 4,
        wait: Duration::from_secs(1),
    })
    .await;
    let mut holder = tunnel(&connector).await;
    assert!(read_header(&mut holder)
        .await
        .expect("tunnel")
        .starts_with(b"HTTP/1.1 200"));
    let mut waiter = tunnel(&connector).await;

    let (header, body) = response(&mut waiter).await;

    assert!(header.starts_with("HTTP/1.1 503 Mirror egress: connection_limit\r\n"));
    assert!(header.contains("\r\nRetry-After: 1\r\n"));
    assert_eq!(
        body,
        "sandbox egress denied (connection_limit): 1 connections are already open in this \
         sandbox; close some or lower the client's parallelism, then retry\n"
    );
    drop(holder);
    let mut next = tunnel(&connector).await;
    assert!(read_header(&mut next)
        .await
        .expect("tunnel after release")
        .starts_with(b"HTTP/1.1 200"));
}

#[tokio::test]
async fn an_admitted_transfer_can_finish_after_its_original_identity_expires() {
    let (mut config, acceptor) = proxy();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("listener");
    config.port = u32::from(listener.local_addr().expect("port").port());
    let server = tokio::spawn(async move {
        let (socket, _) = listener.accept().await.expect("connection");
        let mut tls = acceptor.accept(socket).await.expect("TLS");
        read_header(&mut tls).await.expect("CONNECT");
        tls.write_all(b"HTTP/1.1 200 Connected\r\n\r\n")
            .await
            .expect("response");
        let mut request = [0; 4];
        tls.read_exact(&mut request)
            .await
            .expect("admitted request");
        assert_eq!(&request, b"ping");
        tokio::time::sleep(Duration::from_secs(3)).await;
        tls.write_all(b"pong")
            .await
            .expect("complete admitted transfer");
    });
    let truststore = tempfile::tempdir().expect("truststore directory");
    let connector = EgressConnector::start(config, &truststore.path().join("truststore.jks"))
        .await
        .expect("connector");
    let original_expiry = expiry(2);
    assert!(connector.install(original_expiry, b"mse4.original.signature"));
    let mut client = TcpStream::connect(connector.address).await.expect("client");
    client
        .write_all(b"CONNECT api.github.com:443 HTTP/1.1\r\n\r\n")
        .await
        .expect("CONNECT");
    assert!(read_header(&mut client)
        .await
        .expect("response")
        .starts_with(b"HTTP/1.1 200"));
    client
        .write_all(b"ping")
        .await
        .expect("request admitted before expiry");
    assert!(connector.install(expiry(60), b"mse4.replacement.signature"));
    let mut response = [0; 4];
    tokio::time::timeout(Duration::from_secs(5), client.read_exact(&mut response))
        .await
        .expect("transfer completes")
        .expect("response");
    assert_eq!(&response, b"pong");
    assert!(remaining(original_expiry).is_none());
    server.await.expect("upstream completed");
}

#[tokio::test]
async fn dropping_control_closes_an_established_tunnel() {
    let (mut config, acceptor) = proxy();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("listener");
    config.port = u32::from(listener.local_addr().expect("port").port());
    let server = tokio::spawn(async move {
        let (socket, _) = listener.accept().await.expect("connection");
        let mut tls = acceptor.accept(socket).await.expect("TLS");
        read_header(&mut tls).await.expect("CONNECT");
        tls.write_all(b"HTTP/1.1 200 Connected\r\n\r\n")
            .await
            .expect("response");
        let mut bytes = [0; 1];
        assert!(!matches!(tls.read(&mut bytes).await, Ok(1)));
    });
    let truststore = tempfile::tempdir().expect("truststore directory");
    let connector = EgressConnector::start(config, &truststore.path().join("truststore.jks"))
        .await
        .expect("connector");
    assert!(connector.install(expiry(30), b"mse4.protected.signature"));
    let mut client = TcpStream::connect(connector.address).await.expect("client");
    client
        .write_all(b"CONNECT api.github.com:443 HTTP/1.1\r\n\r\n")
        .await
        .expect("CONNECT");
    assert!(read_header(&mut client)
        .await
        .expect("response")
        .starts_with(b"HTTP/1.1 200"));
    drop(connector);
    let mut byte = [0; 1];
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(2), client.read(&mut byte))
            .await
            .expect("closed")
            .expect("read"),
        0
    );
    server.await.expect("upstream closed");
}

#[tokio::test]
async fn running_bash_tool_uses_automatic_refresh_without_environment_changes() {
    use crate::RunnerCommand;
    use mirror_sandbox::{
        egress_update, EgressEvent, EgressIdentity, EgressUpdate, ExecuteRequest,
    };
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::ReceiverStream;

    let (mut config, acceptor) = proxy();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("listener");
    config.port = u32::from(listener.local_addr().expect("address").port());
    let (seen, mut requests) = mpsc::channel(2);
    let upstream = tokio::spawn(async move {
        for _ in 0..2 {
            let (socket, _) = listener.accept().await.expect("connection");
            let mut tls = acceptor.accept(socket).await.expect("outer TLS");
            let header = read_header(&mut tls).await.expect("CONNECT");
            seen.send(String::from_utf8(header).expect("header"))
                .await
                .expect("evidence");
            tls.write_all(b"HTTP/1.1 200 Connected\r\n\r\n")
                .await
                .expect("response");
            let mut bytes = [0; 4];
            tls.read_exact(&mut bytes)
                .await
                .expect("application request");
            assert_eq!(&bytes, b"ping");
            tls.write_all(b"pong").await.expect("application response");
        }
    });
    let directory = tempfile::tempdir().expect("evidence");
    let before = directory.path().join("before");
    let after = directory.path().join("after");
    let gate = directory.path().join("continue");
    let script = format!(
        r#"
set -eu
address=${{HTTPS_PROXY#http://}}
host=${{address%:*}}
port=${{address##*:}}
request() {{
  exec 3<>/dev/tcp/$host/$port
  printf 'CONNECT api.github.com:443 HTTP/1.1\r\n\r\n' >&3
  IFS= read -r status <&3
  [[ "$status" == $'HTTP/1.1 200 Connection Established\r' ]]
  IFS= read -r empty <&3
  printf ping >&3
  IFS= read -r -N4 reply <&3
  [[ "$reply" == pong ]]
  exec 3>&-
}}
printf '%s %s %s\n' "$$" "$HTTPS_PROXY" "$NO_PROXY" > '{before}'
request
while [[ ! -e '{gate}' ]]; do sleep 0.01; done
request
printf '%s %s %s\n' "$$" "$HTTPS_PROXY" "$NO_PROXY" > '{after}'
"#,
        before = before.display(),
        gate = gate.display(),
        after = after.display()
    );
    let (host, guest) = tokio::io::duplex(64 * 1024);
    let (input, output) = tokio::io::split(guest);
    let served = tokio::spawn(crate::serve(
        input,
        output,
        RunnerCommand {
            program: std::env::var_os("SANDBOXD_BIN")
                .expect("Bazel supplies the production worker")
                .into(),
            args: vec!["run-once".into()],
        },
    ));
    let (input, output) = tokio::io::split(host);
    let closing = watch::channel(false).0;
    let mut client = mirror_sandbox::connect(input, output, closing.clone())
        .await
        .expect("control stream");
    let (updates, receiver) = mpsc::channel(1);
    updates
        .send(EgressUpdate {
            update: Some(egress_update::Update::Configure(config)),
        })
        .await
        .expect("configure");
    let mut events = client
        .egress(ReceiverStream::new(receiver))
        .await
        .expect("egress RPC")
        .into_inner();
    assert_eq!(
        events.message().await.expect("ready report"),
        Some(EgressEvent {
            ready: Some(mirror_sandbox::GuestReady {
                outcome: Some(mirror_sandbox::guest_ready::Outcome::Ready(true)),
            }),
            ..EgressEvent::default()
        })
    );
    assert_eq!(
        events.message().await.expect("request"),
        Some(EgressEvent {
            request_id: 1,
            installed: false,
            ready: None,
        })
    );
    let original_expiry = expiry(6);
    updates
        .send(EgressUpdate {
            update: Some(egress_update::Update::Identity(EgressIdentity {
                request_id: 1,
                expires_at: original_expiry,
                token: b"mse4.first.signature".to_vec(),
            })),
        })
        .await
        .expect("initial identity");
    assert_eq!(
        events.message().await.expect("ack"),
        Some(EgressEvent {
            request_id: 1,
            installed: true,
            ready: None,
        })
    );
    let mut execution = client
        .execute(ExecuteRequest {
            call_id: "running".into(),
            call: Some(mirror_protocol::ToolCall {
                r#type: "function".into(),
                function: Some(mirror_protocol::FunctionCall {
                    name: "bash".into(),
                    arguments: serde_json::json!({"command": script}).to_string(),
                }),
                ..Default::default()
            }),
            timeout_millis: 20_000,
            max_output_bytes: 1024,
        })
        .await
        .expect("execute")
        .into_inner();
    assert!(execution.message().await.expect("admission").is_some());
    assert!(
        tokio::time::timeout(Duration::from_secs(3), requests.recv())
            .await
            .expect("child request")
            .expect("first CONNECT")
            .contains("Bearer mse4.first.signature")
    );
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), events.message())
            .await
            .expect("automatic renewal")
            .expect("request"),
        Some(EgressEvent {
            request_id: 2,
            installed: false,
            ready: None,
        })
    );
    updates
        .send(EgressUpdate {
            update: Some(egress_update::Update::Identity(EgressIdentity {
                request_id: 2,
                expires_at: expiry(60),
                token: b"mse4.second.signature".to_vec(),
            })),
        })
        .await
        .expect("refreshed identity");
    assert_eq!(
        events.message().await.expect("ack"),
        Some(EgressEvent {
            request_id: 2,
            installed: true,
            ready: None,
        })
    );
    tokio::time::sleep(remaining(original_expiry).unwrap_or_default() + Duration::from_millis(20))
        .await;
    std::fs::write(&gate, "continue").expect("release same child after old identity expires");
    assert!(
        tokio::time::timeout(Duration::from_secs(3), requests.recv())
            .await
            .expect("child request")
            .expect("second CONNECT")
            .contains("Bearer mse4.second.signature")
    );
    let completed = tokio::time::timeout(Duration::from_secs(3), execution.message())
        .await
        .expect("completion")
        .expect("response")
        .expect("event");
    assert_matches!(
        completed.event,
        Some(mirror_sandbox::execute_event::Event::Completed(
            mirror_sandbox::ExecuteResponse {
                outcome: Some(mirror_sandbox::CallOutcome::Completed(_)),
                ..
            }
        ))
    );
    let original = std::fs::read_to_string(before).expect("original environment");
    assert_eq!(
        std::fs::read_to_string(after).expect("same child"),
        original
    );
    assert!(original.contains("http://127.0.0.1:") && !original.contains("mse4."));
    drop((execution, events, updates, client));
    tokio::time::timeout(Duration::from_secs(10), served)
        .await
        .expect("bounded shutdown")
        .expect("guest task")
        .expect("shutdown");
    upstream.await.expect("TLS fixture");
}
