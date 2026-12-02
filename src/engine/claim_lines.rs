//! Claim lines, the controlled English of `items/claim_read.py` (design/HLD.md §8, "Reading through the tool"): one
//! claim per line, parsed by fixed code into a fact or a rule for the claim log. Same rules as `parse_line` there:
//!     <name> is [not] [a] <word>
//!     if <name or something> is [not] [a] <word> and <name or it> is [not] <word> then <name or it> is [not] <word>
//!     none
//! Words are lower-cased, articles and generic nouns are dropped, a name or a word may take up to a few words. Only
//! the singular name of a plural ("yumpus" for "yumpuses") is the reader's to write; no inflection is joined here.
use crate::engine::claim_log::{Claim, NamedLiteral};

const ARTICLES: [&str; 3] = ["a", "an", "the"];
const GENERIC_NOUNS: [&str; 7] = ["people", "person", "persons", "thing", "things", "one", "ones"];
const ANY_NAME: [&str; 11] = ["all", "someone", "something", "everyone", "everything", "anyone", "anything", "they", "it", "people", "things"];

/// A parsed line: its claim (None for `none`) and every name and property word it writes, for the copy check.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ParsedLine { pub claim: Option<Claim>, pub words: Vec<String> }

/// The words of a phrase, lower case, without articles and generic nouns.
fn phrase_words(phrase_text: &str) -> Vec<String> {
    phrase_text.split_whitespace().map(str::to_lowercase)
        .filter(|word| !ARTICLES.contains(&word.as_str()) && !GENERIC_NOUNS.contains(&word.as_str())).collect()
}

fn is_any_name(subject: &[String]) -> bool {
    subject.iter().all(|word| ANY_NAME.contains(&word.as_str()))
}

/// (subject words, predicate words, positive) of `<subject> is [not] [a] <predicate>`.
fn literal_parts(literal_text: &str) -> (Vec<String>, Vec<String>, bool) {
    let (subject_text, predicate_text) = literal_text.trim().split_once(" is ").unwrap_or((literal_text.trim(), ""));
    let predicate_tokens: Vec<&str> = predicate_text.split_whitespace().collect();
    let positive = predicate_tokens.first() != Some(&"not");
    let predicate_start = if positive { 0 } else { 1 };
    (phrase_words(subject_text), phrase_words(&predicate_tokens[predicate_start..].join(" ")), positive)
}

fn named_literal(predicate_words: &[String], positive: bool) -> NamedLiteral {
    NamedLiteral { predicate: predicate_words.join(" "), positive }
}

/// One claim, with no `;` in it. The error says what is wrong with the line.
pub fn parse_claim_line(line_text: &str) -> Result<ParsedLine, String> {
    let claim_text = line_text.trim().to_lowercase();
    if claim_text == "none" {
        return Ok(ParsedLine { claim: None, words: Vec::new() });
    }
    let literals: Vec<(Vec<String>, Vec<String>, bool)>;
    let is_rule = claim_text.starts_with("if ");
    if is_rule {
        let (body_text, head_text) = claim_text["if ".len()..].split_once(" then ")
            .ok_or_else(|| "a rule is `if ... then ...`".to_string())?;
        literals = body_text.split(" and ").chain([head_text]).map(literal_parts).collect();
    } else if claim_text.contains(" is ") {
        literals = vec![literal_parts(&claim_text)];
    } else {
        return Err("not a claim line: use `<name> is [not] <word>`, `if ... then ...` or `none`".to_string());
    }
    if literals.iter().any(|(_, predicate_words, _)| predicate_words.is_empty()) {
        return Err("a word is missing after `is`".to_string());
    }
    let mut words: Vec<String> = Vec::new();
    for (subject_words, predicate_words, _) in &literals {
        if !is_any_name(subject_words) {
            words.extend(subject_words.iter().cloned());
        }
        words.extend(predicate_words.iter().cloned());
    }
    if !is_rule {
        let (subject_words, predicate_words, positive) = &literals[0];
        if subject_words.is_empty() {
            return Err("a name is missing before `is`".to_string());
        }
        let literal = named_literal(predicate_words, *positive);
        // a fact about nothing in particular is a rule with an empty body
        let claim = if is_any_name(subject_words) {
            Claim::Rule { body: Vec::new(), head: literal, entity: None }
        } else {
            Claim::Fact { entity: subject_words.join(" "), literal }
        };
        return Ok(ParsedLine { claim: Some(claim), words });
    }
    let head_index = literals.len() - 1;
    // the rule is about its first name, as in claim_read.py; a rule of only "something" and "it" is about everything
    let entity = literals.iter().find(|(subject_words, _, _)| !is_any_name(subject_words)).map(|(subject_words, _, _)| subject_words.join(" "));
    let body = literals[..head_index].iter().map(|(_, predicate_words, positive)| named_literal(predicate_words, *positive)).collect();
    let head = named_literal(&literals[head_index].1, literals[head_index].2);
    Ok(ParsedLine { claim: Some(Claim::Rule { body, head, entity }), words })
}
