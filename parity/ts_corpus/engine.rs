use std::fmt::{self, Display, Formatter};
use std::{collections::BTreeMap, io::{self, Read as Rd}};
use crate::util::*;
use serde::Serialize as _;

/// A tiny engine.
/// Second doc line.
pub struct Engine {
    items: BTreeMap<String, i32>,
}

pub trait Run {
    /// Run it.
    fn run(&self) -> i32;
    fn stop(&self) -> bool {
        true
    }
}

// plain comment, not a doc comment
impl Engine {
    /// Build.
    #[must_use]
    pub fn new() -> Self {
        Engine { items: BTreeMap::new() }
    }

    pub fn score(&self, k: &str) -> Option<i32> {
        let v = self.items.get(k)?;
        if *v > 3 || *v < -3 {
            return Some(0);
        }
        for i in 0..*v {
            while i > 100 {
                break;
            }
        }
        loop {
            if *v == 1 { break; }
            continue;
        }
        Some(*v)
    }

    fn dead(&self) -> i32 {
        return 1;
        #[allow(unreachable_code)]
        2
    }
}

impl Display for Engine {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "engine")
    }
}

fn helper(x: i32) -> Result<i32, String> {
    match x {
        0 => Err("zero".to_string()),
        n if n > 5 => Ok(n),
        _ => Ok(1),
    }
}
