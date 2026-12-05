pub mod hash;
pub mod syncmers;

/// Mirror the upstream error type so the candidate module can be compiled by itself.
#[derive(Debug)]
pub enum InvalidSeedingParameter {
    InvalidParameter(&'static str),
}

impl std::fmt::Display for InvalidSeedingParameter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidParameter(message) => {
                write!(formatter, "Invalid seeding parameter: {message}")
            }
        }
    }
}

impl std::error::Error for InvalidSeedingParameter {}
