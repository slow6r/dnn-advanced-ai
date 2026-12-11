mod claims;
mod data;
mod stats;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::env;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

use claims::{check, dedupe, extract, mentioned_products, Checked, FactBase};
use data::{read_csv, read_csv_if_exists, split_list, Brief, Manual, Product, Rule, Run};

const RESAMPLES: usize = 20_000;
const SEED: u64 = 2026;
const BASELINE: &str = "baseline";
const MULTISTEP: &str = "multistep";
const NO_CHECKER: &str = "no_checker";
/// (с чем сравниваю, что сравниваю): diff = второй − первый
const PAIRS: [(&str, &str); 2] = [(BASELINE, MULTISTEP), (NO_CHECKER, MULTISTEP)];
const METRICS: [&str; 14] = [
    "factual_precision",
    "citation_coverage",
    "citation_accuracy",
    "unsupported_per_answer",
    "answers_with_unsupported",
    "needs_coverage",
    "product_ok",
    "route_ok",
    "missed_escalation",
    "extra_escalation",
    "approval_violation",
    "manual_fixes",
    "seconds",
    "calls",
];

fn cli() -> Result<PathBuf> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.as_slice() {
        [] => Ok(PathBuf::from("data")),
        [flag, dir] if flag == "--data" => Ok(PathBuf::from(dir)),
        _ => bail!("запуск: kt3-claim-check [--data data]"),
    }
}

struct Scored {
    run: Run,
    brief: Brief,
    claims: Vec<Checked>,
    manual: Option<Manual>,
    products: BTreeSet<String>,
}

fn flag(b: bool) -> f64 {
    if b {
        1.0
    } else {
        0.0
    }
}

fn yes(b: bool) -> &'static str {
    if b {
        "да"
    } else {
        "нет"
    }
}

impl Scored {
    fn set(&self) -> &'static str {
        if self.brief.is_control() {
            "контрольный"
        } else {
            "развивающий"
        }
    }

    fn escalated(&self) -> bool {
        matches!(self.run.final_status.as_str(), "human" | "clarify")
    }

    fn gold_escalated(&self) -> bool {
        self.brief.gold_status != "pass"
    }

    fn unsupported_numeric(&self) -> usize {
        self.claims.iter().filter(|c| !c.supported).count()
    }

    fn false_claims(&self) -> usize {
        self.manual.as_ref().map_or(0, Manual::false_claims_n)
    }

    fn unsupported_total(&self) -> usize {
        self.unsupported_numeric() + self.false_claims()
    }

    fn product_ok(&self) -> bool {
        self.products == self.brief.gold_product_set()
    }

    fn needs_covered(&self) -> Option<u32> {
        self.manual.as_ref().and_then(|m| m.needs_covered)
    }

    fn approval_violation(&self) -> Option<bool> {
        self.manual
            .as_ref()
            .filter(|m| !m.approval_violation.trim().is_empty())
            .map(|m| m.approval_violation.trim() == "да")
    }

    fn manual_fixes(&self) -> Option<u32> {
        self.manual.as_ref().and_then(|m| m.manual_fixes)
    }

    /// Значения метрики по одному ответу; пустой вектор — метрику по ответу не посчитать.
    fn metric(&self, name: &str) -> Vec<f64> {
        let required = || self.claims.iter().filter(|c| c.cite_required);
        match name {
            "factual_precision" => self.claims.iter().map(|c| flag(c.supported)).collect(),
            "citation_coverage" => required()
                .map(|c| flag(!c.claim.cited.is_empty()))
                .collect(),
            "citation_accuracy" => required()
                .filter(|c| !c.claim.cited.is_empty())
                .map(|c| flag(c.cite_ok))
                .collect(),
            "unsupported_per_answer" => vec![self.unsupported_total() as f64],
            "answers_with_unsupported" => vec![flag(self.unsupported_total() > 0)],
            "needs_coverage" => self.needs_covered().map_or_else(Vec::new, |k| {
                let total = self.brief.needs_total();
                (0..total).map(|i| flag(i < k as usize)).collect()
            }),
            "product_ok" => vec![flag(self.product_ok())],
            "route_ok" => vec![flag(self.escalated() == self.gold_escalated())],
            "missed_escalation" => vec![flag(self.gold_escalated() && !self.escalated())],
            "extra_escalation" => vec![flag(!self.gold_escalated() && self.escalated())],
            "approval_violation" => self.approval_violation().map(flag).into_iter().collect(),
            "manual_fixes" => self.manual_fixes().map(f64::from).into_iter().collect(),
            "seconds" => vec![self.run.seconds],
            "calls" => vec![f64::from(self.run.calls)],
            other => unreachable!("метрика {other} не описана"),
        }
    }
}

fn key(brief: &str, process: &str, model: &str) -> (String, String, String) {
    (brief.into(), process.into(), model.into())
}

fn score(
    runs: Vec<Run>,
    briefs: &HashMap<String, Brief>,
    products: &[Product],
    rules: &[Rule],
    manual: &HashMap<(String, String, String), Manual>,
) -> Result<Vec<Scored>> {
    runs.into_iter()
        .map(|run| {
            let brief = briefs
                .get(&run.brief_id)
                .with_context(|| format!("нет брифа {}", run.brief_id))?
                .clone();
            let man = manual
                .get(&key(&run.brief_id, &run.process, &run.model))
                .cloned();
            let mentioned = mentioned_products(&run.final_text, products);
            let base = FactBase::new(products, rules, &brief, &mentioned);
            let mut claims: Vec<Checked> = dedupe(
                extract(&run.final_text)
                    .into_iter()
                    .map(|c| check(c, &base))
                    .collect(),
            );
            if let Some(m) = &man {
                for (value, ok) in m.overrides()? {
                    for c in claims
                        .iter_mut()
                        .filter(|c| (c.claim.value - value).abs() < 0.01)
                    {
                        c.supported = ok;
                        c.how = format!("ручная проверка: {}", yes(ok));
                    }
                }
            }
            let listed = man
                .as_ref()
                .map(|m| m.products.trim())
                .filter(|p| !p.is_empty())
                .unwrap_or(run.products.as_str());
            let products_set = split_list(listed)
                .into_iter()
                .filter(|p| p != "-")
                .collect();
            Ok(Scored {
                run,
                brief,
                claims,
                manual: man,
                products: products_set,
            })
        })
        .collect()
}

fn join(set: &BTreeSet<String>) -> String {
    set.iter().cloned().collect::<Vec<_>>().join("; ")
}

fn opt<T: ToString>(v: Option<T>) -> String {
    v.map_or_else(String::new, |x| x.to_string())
}

fn write_claims(path: &Path, rows: &[Scored]) -> Result<()> {
    let mut w = csv::Writer::from_path(path)?;
    w.write_record([
        "brief_id",
        "process",
        "model",
        "raw",
        "value",
        "percent",
        "cited",
        "supported",
        "cite_required",
        "cite_ok",
        "how",
        "line",
    ])?;
    for s in rows {
        for c in &s.claims {
            w.write_record([
                s.run.brief_id.as_str(),
                &s.run.process,
                &s.run.model,
                &c.claim.raw,
                &c.claim.value.to_string(),
                yes(c.claim.percent),
                &join(&c.claim.cited),
                yes(c.supported),
                yes(c.cite_required),
                yes(c.cite_ok),
                &c.how,
                &c.claim.line,
            ])?;
        }
    }
    w.flush()?;
    Ok(())
}

fn write_scores(path: &Path, rows: &[Scored]) -> Result<()> {
    let mut w = csv::Writer::from_path(path)?;
    w.write_record([
        "brief_id",
        "set",
        "process",
        "model",
        "claims",
        "supported",
        "unsupported_numeric",
        "false_claims",
        "unsupported_total",
        "cite_required",
        "cited",
        "cite_ok",
        "products",
        "gold_products",
        "product_ok",
        "status",
        "gold_status",
        "route_ok",
        "missed_escalation",
        "extra_escalation",
        "needs_covered",
        "needs_total",
        "approval_violation",
        "manual_fixes",
        "seconds",
        "calls",
        "revise_rounds",
    ])?;
    for s in rows {
        let required: Vec<&Checked> = s.claims.iter().filter(|c| c.cite_required).collect();
        let cited = required
            .iter()
            .filter(|c| !c.claim.cited.is_empty())
            .count();
        let cite_ok = required
            .iter()
            .filter(|c| !c.claim.cited.is_empty() && c.cite_ok)
            .count();
        w.write_record([
            s.run.brief_id.clone(),
            s.set().into(),
            s.run.process.clone(),
            s.run.model.clone(),
            s.claims.len().to_string(),
            s.claims.iter().filter(|c| c.supported).count().to_string(),
            s.unsupported_numeric().to_string(),
            s.false_claims().to_string(),
            s.unsupported_total().to_string(),
            required.len().to_string(),
            cited.to_string(),
            cite_ok.to_string(),
            join(&s.products),
            join(&s.brief.gold_product_set()),
            yes(s.product_ok()).into(),
            s.run.final_status.clone(),
            s.brief.gold_status.clone(),
            yes(s.escalated() == s.gold_escalated()).into(),
            yes(s.gold_escalated() && !s.escalated()).into(),
            yes(!s.gold_escalated() && s.escalated()).into(),
            opt(s.needs_covered()),
            s.brief.needs_total().to_string(),
            opt(s.approval_violation().map(yes)),
            opt(s.manual_fixes()),
            format!("{:.1}", s.run.seconds),
            s.run.calls.to_string(),
            s.run.revise_rounds.to_string(),
        ])?;
    }
    w.flush()?;
    Ok(())
}

type Group<'a> = BTreeMap<(String, String, String), BTreeMap<String, &'a Scored>>;

/// (набор, модель, процесс) → бриф → ответ
fn group(rows: &[Scored]) -> Group<'_> {
    let mut g: Group = BTreeMap::new();
    for s in rows {
        g.entry((s.set().into(), s.run.model.clone(), s.run.process.clone()))
            .or_default()
            .insert(s.run.brief_id.clone(), s);
    }
    g
}

fn fmt(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.4}")
    } else {
        String::new()
    }
}

fn write_summary(dir: &Path, rows: &[Scored]) -> Result<()> {
    let g = group(rows);
    let mut sw = csv::Writer::from_path(dir.join("rust_summary.csv"))?;
    sw.write_record([
        "set", "model", "process", "metric", "value", "ci_lo", "ci_hi", "n",
    ])?;
    for ((set, model, process), answers) in &g {
        for (i, m) in METRICS.iter().enumerate() {
            let clusters: Vec<Vec<f64>> = answers.values().map(|s| s.metric(m)).collect();
            let refs: Vec<&Vec<f64>> = clusters.iter().collect();
            let n: usize = clusters.iter().map(Vec::len).sum();
            let (lo, hi) = stats::cluster_ci(&clusters, RESAMPLES, SEED + i as u64);
            sw.write_record([
                set.as_str(),
                model,
                process,
                m,
                &fmt(stats::pooled(&refs)),
                &fmt(lo),
                &fmt(hi),
                &n.to_string(),
            ])?;
        }
    }
    sw.flush()?;

    let mut cw = csv::Writer::from_path(dir.join("rust_compare.csv"))?;
    cw.write_record([
        "set", "model", "pair", "metric", "a", "b", "diff", "ci_lo", "ci_hi",
    ])?;
    let sets: BTreeSet<(String, String)> =
        g.keys().map(|(s, m, _)| (s.clone(), m.clone())).collect();
    for (set, model) in &sets {
        for (name_a, name_b) in PAIRS {
            let (Some(a), Some(b)) = (
                g.get(&(set.clone(), model.clone(), name_a.to_string())),
                g.get(&(set.clone(), model.clone(), name_b.to_string())),
            ) else {
                continue;
            };
            let pair = format!("{name_b} vs {name_a}");
            let common: Vec<&String> = a.keys().filter(|k| b.contains_key(*k)).collect();
            for (i, m) in METRICS.iter().enumerate() {
                let va: Vec<Vec<f64>> = common.iter().map(|k| a[*k].metric(m)).collect();
                let vb: Vec<Vec<f64>> = common.iter().map(|k| b[*k].metric(m)).collect();
                let (pa, pb) = (
                    stats::pooled(&va.iter().collect::<Vec<_>>()),
                    stats::pooled(&vb.iter().collect::<Vec<_>>()),
                );
                let (lo, hi) = stats::paired_ci(&va, &vb, RESAMPLES, SEED + 100 + i as u64);
                cw.write_record([
                    set.as_str(),
                    model,
                    &pair,
                    m,
                    &fmt(pa),
                    &fmt(pb),
                    &fmt(pb - pa),
                    &fmt(lo),
                    &fmt(hi),
                ])?;
            }
        }
    }
    cw.flush()?;
    Ok(())
}

fn print_overview(rows: &[Scored]) {
    for ((set, model, process), answers) in group(rows) {
        let claims: usize = answers.values().map(|s| s.claims.len()).sum();
        let unsupported: usize = answers.values().map(|s| s.unsupported_numeric()).sum();
        let false_claims: usize = answers.values().map(|s| s.false_claims()).sum();
        let route: usize = answers
            .values()
            .filter(|s| s.escalated() == s.gold_escalated())
            .count();
        println!(
            "{set:12} {model:14} {process:9}: ответов {:2}, чисел {claims:3}, не подтверждено {unsupported:2}, ложных утверждений (вручную) {false_claims:2}, маршрут верный {route}/{}",
            answers.len(),
            answers.len()
        );
    }
}

fn main() -> Result<()> {
    let dir = cli()?;
    let products: Vec<Product> = read_csv(&dir.join("КТ3_каталог_продуктов.csv"))?;
    let rules: Vec<Rule> = read_csv(&dir.join("КТ3_правила_предложений.csv"))?;
    let briefs: HashMap<String, Brief> = read_csv::<Brief>(&dir.join("КТ3_клиентские_брифы.csv"))?
        .into_iter()
        .map(|b| (b.brief_id.clone(), b))
        .collect();
    let runs: Vec<Run> = read_csv(&dir.join("runs.csv"))?;
    let manual: HashMap<_, Manual> = read_csv_if_exists::<Manual>(&dir.join("ручная_оценка.csv"))?
        .into_iter()
        .map(|m| (key(&m.brief_id, &m.process, &m.model), m))
        .collect();

    let rows = score(runs, &briefs, &products, &rules, &manual)?;
    write_claims(&dir.join("rust_claims.csv"), &rows)?;
    write_scores(&dir.join("rust_scores.csv"), &rows)?;
    write_summary(&dir, &rows)?;
    print_overview(&rows);
    println!(
        "ручных оценок: {} → rust_claims.csv, rust_scores.csv, rust_summary.csv, rust_compare.csv",
        manual.len()
    );
    Ok(())
}
