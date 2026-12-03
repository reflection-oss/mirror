mod web_browse;
mod web_search;
#[cfg(test)]
pub(crate) mod web_test_provider;
#[cfg(test)]
pub(crate) mod web_test_server;

pub use web_browse::*;
pub use web_search::*;
