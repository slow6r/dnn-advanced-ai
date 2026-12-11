use std::collections::BTreeSet;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result};
use serde::de::DeserializeOwned;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Product {
    pub product_id: String,
    pub name: String,
    pub price_rub: f64,
    pub price_unit: String,
    pub min_qty: Option<f64>,
    pub max_qty: Option<f64>,
    pub capabilities: String,
    pub limitations: String,
    pub deploy_days: String,
    pub source_id: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Rule {
    pub rule_id: String,
    pub rule: String,
    pub source_id: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Brief {
    pub brief_id: String,
    pub mandatory: String,
    pub brief_text: String,
    pub gold_products: String,
    pub gold_status: String,
    pub gold_needs: String,
}

impl Brief {
    pub fn is_control(&self) -> bool {
        self.mandatory.trim() == "да"
    }

    pub fn needs_total(&self) -> usize {
        split_list(&self.gold_needs).len()
    }

    pub fn gold_product_set(&self) -> BTreeSet<String> {
        split_list(&self.gold_products).into_iter().collect()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Run {
    pub brief_id: String,
    pub process: String,
    pub model: String,
    pub products: String,
    pub final_status: String,
    pub final_text: String,
    pub seconds: f64,
    pub calls: u32,
    pub revise_rounds: u32,
}

/// Ручная оценка ответа: то, что правилами не проверить (функции, обещания, правки менеджера).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Manual {
    pub brief_id: String,
    pub process: String,
    pub model: String,
    pub products: String,
    pub needs_covered: Option<u32>,
    pub false_claims: String,
    pub numeric_overrides: String,
    pub approval_violation: String,
    pub manual_fixes: Option<u32>,
}

impl Manual {
    pub fn false_claims_n(&self) -> usize {
        split_list(&self.false_claims).len()
    }

    /// `7920=да; 30=нет` → [(7920, true), (30, false)]
    pub fn overrides(&self) -> Result<Vec<(f64, bool)>> {
        split_list(&self.numeric_overrides)
            .iter()
            .map(|item| {
                let (v, flag) = item
                    .split_once('=')
                    .with_context(|| format!("правка без '=': {item}"))?;
                let value: f64 = v
                    .trim()
                    .replace(' ', "")
                    .parse()
                    .with_context(|| format!("не число в правке: {item}"))?;
                Ok((value, flag.trim() == "да"))
            })
            .collect()
    }
}

pub fn split_list(s: &str) -> Vec<String> {
    s.split(';')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(String::from)
        .collect()
}

pub fn read_csv<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    let file = File::open(path).with_context(|| format!("не открыть {}", path.display()))?;
    csv::Reader::from_reader(file)
        .deserialize()
        .enumerate()
        .map(|(i, row)| row.with_context(|| format!("{}: строка {}", path.display(), i + 2)))
        .collect()
}

pub fn read_csv_if_exists<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    if path.exists() {
        read_csv(path)
    } else {
        Ok(Vec::new())
    }
}
