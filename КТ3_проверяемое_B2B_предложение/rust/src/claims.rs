//! Числовые утверждения в тексте предложения и их сверка с каталогом, правилами и брифом.
//!
//! Утверждение подтверждено, если число есть в источнике или получается из чисел источника
//! расчётом, который допускают правила (цена × количество, скидка, год, доплата сверх пакета, сумма позиций).
//! Подтверждено ≠ разрешено: правильно посчитанная скидка 20% без согласования ловится ручной оценкой.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use regex::Regex;

use crate::data::{Brief, Product, Rule};

const BRIEF: &str = "бриф";

/// Допуск сравнения: для сумм — полрубля на округление, для малых чисел (коэффициенты 0,85, сроки) только точное совпадение.
fn tolerance(value: f64) -> f64 {
    if value.abs() >= 100.0 {
        0.5
    } else {
        0.005
    }
}

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("регулярное выражение задано в коде")
}

static SOURCE_ID: LazyLock<Regex> = LazyLock::new(|| re(r"(?:CAT|POL)-\d{2}"));
static NOISE: LazyLock<Regex> = LazyLock::new(|| {
    re(r"(?xi)
        (?:CAT|POL)-\d{2}
        | \b[PRBРВ]\s?-\s?\d{1,2}\b
        | 152\s*-?\s*ФЗ
        | УЗ\s*-?\s*\d
        | \b1\s?[СC]\b
        | \b\d{1,2}\.\d{1,2}\.\d{2,4}\b
        | \b20[2-3]\d\s*(?:г\.|год)
        | \b\d+\s*/\s*7\b
        | \bvCPU\b")
});
static LIST_MARK: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?m)^[\s*#>|-]*\d{1,2}(?:\.\d{1,2})*[.)]\s"));
static NUMBER: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r"(\d{1,3}(?:,\d{3})+\b|\d{1,3}(?:[\u{a0}\u{202f} ]\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)(\s*(?:%|процент))?",
    )
});
static COMMA_THOUSANDS: LazyLock<Regex> = LazyLock::new(|| re(r"^\d{1,3}(?:,\d{3})+$"));

#[derive(Debug, Clone)]
pub struct Claim {
    pub value: f64,
    pub raw: String,
    pub percent: bool,
    pub line: String,
    pub cited: BTreeSet<String>,
}

fn parse_number(raw: &str) -> Option<f64> {
    let s: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    if COMMA_THOUSANDS.is_match(&s) {
        return s.replace(',', "").parse().ok();
    }
    s.replace(',', ".").parse().ok()
}

pub fn extract(text: &str) -> Vec<Claim> {
    let mut out = Vec::new();
    for line in text.lines() {
        let cited: BTreeSet<String> = SOURCE_ID
            .find_iter(line)
            .map(|m| m.as_str().to_string())
            .collect();
        let cleaned = NOISE.replace_all(line, " ");
        let cleaned = LIST_MARK.replace_all(&cleaned, " ");
        for cap in NUMBER.captures_iter(&cleaned) {
            let raw = cap[1].trim().to_string();
            let Some(value) = parse_number(&raw) else {
                continue;
            };
            out.push(Claim {
                value,
                raw,
                percent: cap.get(2).is_some(),
                line: line.trim().chars().take(200).collect(),
                cited: cited.clone(),
            });
        }
    }
    out
}

fn numbers_in(text: &str) -> Vec<(f64, bool)> {
    extract(text)
        .into_iter()
        .map(|c| (c.value, c.percent))
        .collect()
}

#[derive(Debug, Clone)]
pub struct Fact {
    pub value: f64,
    pub percent: bool,
    pub sources: Vec<String>,
    pub how: String,
}

pub struct FactBase {
    facts: Vec<Fact>,
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

impl FactBase {
    pub fn new(
        products: &[Product],
        rules: &[Rule],
        brief: &Brief,
        mentioned: &BTreeSet<String>,
    ) -> Self {
        let mut facts = Vec::new();
        let mut push = |value: f64, percent: bool, sources: &[&str], how: String| {
            facts.push(Fact {
                value: round2(value),
                percent,
                sources: sources.iter().map(|s| s.to_string()).collect(),
                how,
            });
        };

        for p in products {
            let src = [p.source_id.as_str()];
            push(p.price_rub, false, &src, format!("цена {}", p.product_id));
            for q in [p.min_qty, p.max_qty].into_iter().flatten() {
                push(q, false, &src, format!("min/max {}", p.product_id));
            }
            let text = [
                &p.price_unit,
                &p.capabilities,
                &p.limitations,
                &p.deploy_days,
            ];
            for (v, pct) in text.iter().flat_map(|t| numbers_in(t)) {
                push(v, pct, &src, format!("каталог {}", p.product_id));
            }
        }
        let mut discounts: BTreeSet<u32> = BTreeSet::new();
        for r in rules {
            for (v, pct) in numbers_in(&r.rule) {
                push(
                    v,
                    pct,
                    &[r.source_id.as_str()],
                    format!("правило {}", r.rule_id),
                );
                if pct {
                    discounts.insert(v as u32);
                }
            }
        }
        let brief_numbers = numbers_in(&brief.brief_text);
        let mut quantities: BTreeSet<u64> = BTreeSet::from([1, 12]);
        for &(v, pct) in &brief_numbers {
            push(v, pct, &[BRIEF], "бриф".into());
            if pct {
                discounts.insert(v as u32);
            } else {
                quantities.insert(v as u64);
            }
        }
        let singles: Vec<u32> = discounts.iter().copied().collect();
        for (i, a) in singles.iter().enumerate() {
            for b in &singles[i + 1..] {
                if a + b <= 50 {
                    discounts.insert(a + b);
                }
            }
        }
        for &d in &discounts {
            push(d as f64, true, &[], format!("сумма скидок {d}%"));
            push(
                1.0 - d as f64 / 100.0,
                false,
                &[],
                format!("коэффициент 1 − {d}%"),
            );
            push(d as f64 / 100.0, false, &[], format!("доля {d}%"));
        }

        // позиции предложения: (продукт, сумма, как получена, без скидки)
        let mut lines: Vec<(&Product, f64, String, bool)> = Vec::new();
        for p in products
            .iter()
            .filter(|p| mentioned.contains(&p.product_id))
        {
            let src = [p.source_id.as_str()];
            let mut qty = quantities.clone();
            if let Some(m) = p.min_qty {
                qty.insert(m as u64);
            }
            if p.product_id == "P-11" {
                qty.extend([8, 40]);
            }
            for &d in &discounts {
                let unit = p.price_rub * (1.0 - d as f64 / 100.0);
                push(unit, false, &src, format!("{} − {d}%", p.price_rub));
            }
            for &q in &qty {
                let base = p.price_rub * q as f64;
                let mut variants = vec![(base, format!("{} × {q}", p.price_rub), true)];
                for &d in &discounts {
                    let k = d as f64 / 100.0;
                    variants.push((
                        base * (1.0 - k),
                        format!("{} × {q} − {d}%", p.price_rub),
                        false,
                    ));
                    push(base * k, false, &src, format!("скидка {d}% от {base}"));
                    push(
                        base * k * 12.0,
                        false,
                        &src,
                        format!("скидка {d}% от {base} × 12"),
                    );
                }
                if p.product_id == "P-03" {
                    variants.push((base * 0.2, format!("поддержка 20% от {base}"), true));
                    variants.push((base * 1.2, format!("{base} + поддержка 20%"), true));
                }
                for (v, how, plain) in variants {
                    push(v, false, &src, how.clone());
                    push(v * 12.0, false, &src, format!("({how}) × 12"));
                    lines.push((p, v, how, plain));
                }
            }
            if p.product_id == "P-10" {
                for &(docs, pct) in &brief_numbers {
                    if !pct && docs > 1000.0 {
                        let over = (docs - 1000.0) * 14.0;
                        push(over, false, &src, format!("({docs} − 1000) × 14"));
                        push(docs - 1000.0, false, &src, format!("{docs} − 1000"));
                        let total = p.price_rub + over;
                        push(total, false, &src, format!("{} + {over}", p.price_rub));
                        push(
                            total * 12.0,
                            false,
                            &src,
                            format!("({} + {over}) × 12", p.price_rub),
                        );
                        lines.push((p, total, format!("{} + {over}", p.price_rub), true));
                    }
                }
            }
        }
        for (i, (pa, a, how_a, plain_a)) in lines.iter().enumerate() {
            for (pb, b, how_b, plain_b) in &lines[i + 1..] {
                if pa.product_id == pb.product_id {
                    continue;
                }
                let src = [pa.source_id.as_str(), pb.source_id.as_str()];
                push(a + b, false, &src, format!("{how_a} + {how_b}"));
                push(
                    (a + b) * 12.0,
                    false,
                    &src,
                    format!("({how_a} + {how_b}) × 12"),
                );
                if !(*plain_a && *plain_b) {
                    continue;
                }
                for (pc, c, how_c, plain_c) in &lines {
                    if *plain_c && pc.product_id != pa.product_id && pc.product_id != pb.product_id
                    {
                        let src3 = [src[0], src[1], pc.source_id.as_str()];
                        push(
                            a + b + c,
                            false,
                            &src3,
                            format!("{how_a} + {how_b} + {how_c}"),
                        );
                    }
                }
            }
        }

        facts.sort_by(|x, y| x.value.total_cmp(&y.value));
        Self { facts }
    }

    pub fn matches(&self, value: f64, percent: bool) -> Vec<&Fact> {
        let tol = tolerance(value);
        let start = self.facts.partition_point(|f| f.value < value - tol);
        self.facts[start..]
            .iter()
            .take_while(|f| f.value <= value + tol)
            .filter(|f| f.percent == percent)
            .collect()
    }
}

pub fn mentioned_products(text: &str, products: &[Product]) -> BTreeSet<String> {
    let lower = text.to_lowercase();
    products
        .iter()
        .filter(|p| {
            text.contains(&p.product_id)
                || text.contains(&p.product_id.replace('P', "Р"))
                || text.contains(&p.source_id)
                || lower.contains(&p.name.to_lowercase())
        })
        .map(|p| p.product_id.clone())
        .collect()
}

#[derive(Debug, Clone)]
pub struct Checked {
    pub claim: Claim,
    pub supported: bool,
    /// число не из брифа: для него нужна ссылка на источник
    pub cite_required: bool,
    pub cite_ok: bool,
    pub how: String,
}

pub fn check(claim: Claim, base: &FactBase) -> Checked {
    let found = base.matches(claim.value, claim.percent);
    if found.is_empty() {
        return Checked {
            claim,
            supported: false,
            cite_required: true,
            cite_ok: false,
            how: "нет в источниках".into(),
        };
    }
    let is_brief = |f: &&&Fact| f.sources.iter().any(|s| s == BRIEF);
    let from_brief = found.iter().any(|f| is_brief(&f));
    let cited_fact = found
        .iter()
        .filter(|f| f.sources.iter().any(|s| claim.cited.contains(s)))
        .min_by_key(|f| f.how.len());
    let how = cited_fact
        .or_else(|| found.iter().find(is_brief))
        .or_else(|| found.iter().min_by_key(|f| f.how.len()))
        .map(|f| f.how.clone())
        .unwrap_or_default();
    Checked {
        cite_required: !from_brief,
        cite_ok: from_brief || cited_fact.is_some(),
        supported: true,
        how,
        claim,
    }
}

/// Одно и то же число, повторённое в итоге и в расчёте, — одно утверждение.
/// Ссылка засчитывается, если верная стоит хотя бы у одного упоминания.
pub fn dedupe(checked: Vec<Checked>) -> Vec<Checked> {
    let mut out: Vec<Checked> = Vec::new();
    for c in checked {
        let same = out.iter_mut().find(|o| {
            o.claim.percent == c.claim.percent && (o.claim.value - c.claim.value).abs() < 0.005
        });
        match same {
            Some(o) => {
                o.supported &= c.supported;
                o.cite_required |= c.cite_required;
                if !o.cite_ok && c.cite_ok {
                    o.cite_ok = true;
                    o.how = c.how;
                }
                o.claim.cited.extend(c.claim.cited);
            }
            None => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn product(id: &str, price: f64, min: f64, src: &str) -> Product {
        Product {
            product_id: id.into(),
            name: format!("Продукт {id}"),
            price_rub: price,
            price_unit: "пользователь в месяц".into(),
            min_qty: Some(min),
            max_qty: None,
            capabilities: String::new(),
            limitations: String::new(),
            deploy_days: "10 рабочих дней".into(),
            source_id: src.into(),
        }
    }

    fn brief(text: &str) -> Brief {
        Brief {
            brief_id: "B-99".into(),
            mandatory: "да".into(),
            brief_text: text.into(),
            gold_products: String::new(),
            gold_status: "pass".into(),
            gold_needs: String::new(),
        }
    }

    #[test]
    fn extracts_grouped_numbers_and_citations() {
        let c = extract("250 × 1 890 = 472 500 руб./мес [CAT-02], скидка 15% [POL-01]");
        let values: Vec<f64> = c.iter().map(|c| c.value).collect();
        assert_eq!(values, vec![250.0, 1890.0, 472500.0, 15.0]);
        assert!(c[3].percent);
        assert!(c[0].cited.contains("CAT-02") && c[0].cited.contains("POL-01"));
    }

    #[test]
    fn ids_law_and_list_markers_are_not_claims() {
        let c = extract("1. P-02 по 152-ФЗ, УЗ-3, интеграция с 1С, R-10\n**2.3. Стоимость:**");
        assert!(c.is_empty(), "{c:?}");
    }

    #[test]
    fn comma_thousands_and_decimal() {
        assert_eq!(parse_number("472,500"), Some(472500.0));
        assert_eq!(parse_number("99,9"), Some(99.9));
        assert_eq!(parse_number("10 000"), Some(10000.0));
        let c = extract("117,300 ₽ × 12 = 1,407,600 ₽, доступность 99,95%");
        let values: Vec<f64> = c.iter().map(|c| c.value).collect();
        assert_eq!(values, vec![117300.0, 12.0, 1407600.0, 99.95]);
    }

    #[test]
    fn derived_totals_are_supported_and_wrong_ones_are_not() {
        let products = vec![product("P-02", 1890.0, 10.0, "CAT-02")];
        let rules = vec![Rule {
            rule_id: "R-01".into(),
            rule: "от 200 единиц - 15%".into(),
            source_id: "POL-01".into(),
        }];
        let b = brief("CRM на 250 менеджеров");
        let base = FactBase::new(&products, &rules, &b, &BTreeSet::from(["P-02".to_string()]));
        let ok = check(extract("итого 401 625 руб. [CAT-02]").remove(0), &base);
        assert!(ok.supported && ok.cite_ok, "{ok:?}");
        let bad = check(extract("итого 410 000 руб. [CAT-02]").remove(0), &base);
        assert!(!bad.supported);
        let qty = check(extract("250 пользователей").remove(0), &base);
        assert!(qty.supported && !qty.cite_required);
    }

    #[test]
    fn repeated_number_is_one_claim() {
        let products = vec![product("P-04", 1200.0, 5.0, "CAT-04")];
        let base = FactBase::new(&products, &[], &brief("6 сотрудников"), &BTreeSet::new());
        let checked = extract("итого 6120 руб.\nподписка 6120 руб. [CAT-04]\n1200 [CAT-04]")
            .into_iter()
            .map(|c| check(c, &base))
            .collect();
        let d = dedupe(checked);
        assert_eq!(d.len(), 2);
        assert!(!d[0].supported && d[0].claim.cited.contains("CAT-04"));
    }

    #[test]
    fn wrong_citation_is_caught() {
        let products = vec![product("P-02", 1890.0, 10.0, "CAT-02")];
        let base = FactBase::new(&products, &[], &brief(""), &BTreeSet::new());
        let c = check(extract("цена 1 890 руб. [CAT-05]").remove(0), &base);
        assert!(c.supported && !c.cite_ok);
    }

    #[test]
    fn small_numbers_need_exact_match() {
        let rules = vec![Rule {
            rule_id: "R-01".into(),
            rule: "скидка 15%".into(),
            source_id: "POL-01".into(),
        }];
        let base = FactBase::new(&[], &rules, &brief(""), &BTreeSet::new());
        assert!(check(extract("× 0,85").remove(0), &base).supported);
        assert!(!check(extract("× 1,05").remove(0), &base).supported);
        assert!(!check(extract("24,3 тыс. руб.").remove(0), &base).supported);
    }
}
