// The data pipe's candidates: only numbers the record writes (within the allowed values), or unknown. And the
// retrieval interface that feeds it.
use reason_lm::engine::extract::{UNKNOWN, candidates, extraction_prompt, numbers_in, numbers_with_unit};
use reason_lm::engine::modules::ModuleVariable;
use reason_lm::engine::retrieve::{DirectoryRetriever, Retriever};

fn variable(json: &str) -> ModuleVariable {
    serde_json::from_str(json).unwrap()
}

#[test]
fn numbers_are_copied_as_written() {
    assert_eq!(numbers_in("Pt 64yo, wt 72.5 kg, ht 1.78m; dose 1,800 mg on day-3; score -1"),
               vec!["64", "72.5", "1.78", "1800", "3", "-1"]);
    assert_eq!(numbers_in("rs3918290 and v2.0, then 12, 12."), vec!["12"]);
}

#[test]
fn candidates_keep_allowed_values_and_end_with_unknown() {
    let score = variable(r#"{"name": "activity_score", "sort": "real", "role": "input", "allowed": ["0", "0.5", "1", "1.5", "2"]}"#);
    assert_eq!(candidates("DPYD activity score 1.5 (age 64, 2 copies)", &score), vec!["1.5", "2", UNKNOWN]);
    let flag = variable(r#"{"name": "on_warfarin", "sort": "bool", "role": "input"}"#);
    assert_eq!(candidates("anything", &flag), vec!["true", "false", UNKNOWN]);
    let area = variable(r#"{"name": "body_surface_area", "sort": "real", "role": "input", "unit": "m2", "description": "body surface area"}"#);
    assert_eq!(candidates("no numbers here", &area), vec![UNKNOWN]);
    assert!(extraction_prompt("rec", &area).contains("What is the body surface area (in m2)?"));
}

#[test]
fn names_are_copied_whole() {
    let allele = variable(r#"{"name": "first_allele", "sort": "name", "role": "input", "allowed": ["*1", "*2", "*2A", "c.1905+1G>A", "HapB3"]}"#);
    assert_eq!(candidates("DPYD *1/*2A (c.1905+1g>a), hapb3 negative", &allele), vec!["*1", "*2A", "c.1905+1G>A", "HapB3", UNKNOWN]);
    assert_eq!(candidates("genotype DPYD*2A; *13 not seen; HapB3x", &allele), vec!["*2A", UNKNOWN]);
}

#[test]
fn aliases_are_offered_as_their_allowed_name() {
    let allele = variable(r#"{"name": "first_allele", "sort": "name", "role": "input", "allowed": ["c.1905+1G>A (*2A)", "Reference", "HapB3 (full)"],
                             "aliases": {"*2A": "c.1905+1G>A (*2A)", "c.1905+1G>A": "c.1905+1G>A (*2A)", "*1": "Reference", "hapb3": "HapB3 (full)"}}"#);
    assert_eq!(candidates("DPYD *2A and c.1905+1G>A", &allele), vec!["c.1905+1G>A (*2A)", UNKNOWN]);
    assert_eq!(candidates("genotype *1/HapB3, reference seen", &allele), vec!["Reference", "HapB3 (full)", UNKNOWN]);
    assert_eq!(candidates("*2 and *1A only", &allele), vec![UNKNOWN]);
}

fn real_input(name: &str, unit: &str, unit_spellings: &str) -> ModuleVariable {
    variable(&format!(r#"{{"name": "{name}", "sort": "real", "role": "input", "unit": "{unit}", "unit_spellings": {unit_spellings}}}"#))
}

#[test]
fn numbers_written_with_the_unit_win() {
    let record = "Pt 58 F, rectal ca. Ht 164 cm, wt 70 kg. DPYD genotype *1/*2A. Plan capecitabine 1250 mg/m2 BD.";
    assert_eq!(candidates(record, &real_input("weight_kg", "kg", "[]")), vec!["70", UNKNOWN]);
    assert_eq!(candidates(record, &real_input("height_cm", "cm", "[]")), vec!["164", UNKNOWN]);
    assert_eq!(candidates(record, &real_input("planned_dose", "mg/m2", "[]")), vec!["1250", UNKNOWN]);
    assert_eq!(candidates("Plan 1250 mg/m\u{b2} daily", &real_input("planned_dose", "mg/m2", "[]")), vec!["1250", UNKNOWN]);
    assert_eq!(candidates("wt 70kg, 72 KGs earlier", &real_input("weight_kg", "kg", "[]")), vec!["70", "72", UNKNOWN]);
}

#[test]
fn a_unit_must_end_the_word_and_not_be_another_unit() {
    assert_eq!(numbers_with_unit("BSA 1.8 m2, 170 cm", &["cm".to_string()]), vec!["170"]);
    assert_eq!(numbers_with_unit("1.8 m2 and 1.9 m\u{b2}", &["m2".to_string()]), vec!["1.8", "1.9"]);
    assert!(numbers_with_unit("12 cmd, 5 cm2, 5 cm\u{b2}", &["cm".to_string()]).is_empty());
    assert!(numbers_with_unit("1250 mg/m2", &["mg".to_string()]).is_empty());
    assert_eq!(numbers_with_unit("height 164 centimetres", &["cm".to_string(), "centimetres".to_string()]), vec!["164"]);
}

#[test]
fn declared_spellings_count_like_the_unit() {
    let height = real_input("height_cm", "cm", r#"["centimetres"]"#);
    assert_eq!(candidates("Height 164 centimetres, weight 70", &height), vec!["164", UNKNOWN]);
    assert_eq!(candidates("Height 164 centimeters, weight 70", &height), vec!["164", "70", UNKNOWN]);
}

#[test]
fn without_a_number_written_with_the_unit_every_number_is_offered() {
    assert_eq!(candidates("BSA 1.8 m2, weight 70", &real_input("height_cm", "cm", "[]")), vec!["1.8", "70", UNKNOWN]);
    assert_eq!(candidates("height 164, dose 1250", &real_input("height", "", "[]")), vec!["164", "1250", UNKNOWN]);
}

#[test]
fn retrieval_ranks_paragraphs_by_shared_words() {
    let directory = std::env::temp_dir().join("retrieval_test_documents");
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(directory.join("labs.txt"), "Height 178 cm, weight 72 kg.\n\nDPYD genotype: activity score 1.5.").unwrap();
    std::fs::write(directory.join("notes.txt"), "Planned capecitabine dose 1000 mg/m2 twice daily.").unwrap();
    std::fs::write(directory.join("ignored.md"), "activity score 0").unwrap();
    let retriever = DirectoryRetriever::new(&directory).unwrap();
    let passages = retriever.retrieve("DPYD activity score", 2);
    assert_eq!(passages.len(), 1);
    assert_eq!((passages[0].source.as_str(), passages[0].text.as_str()), ("labs.txt", "DPYD genotype: activity score 1.5."));
    assert_eq!(retriever.retrieve("planned dose", 5)[0].source, "notes.txt");
    assert!(retriever.retrieve("zzz", 5).is_empty());
}

#[test]
fn the_realistic_cpic_texts_keep_every_stated_number_among_the_unit_filtered_candidates() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../items/cpic");
    let Ok(cases_text) = std::fs::read_to_string(root.join("realistic/cases.jsonl")) else { return };
    let module: reason_lm::engine::modules::Module = serde_json::from_str(&std::fs::read_to_string(root.join("dpyd-module.json")).unwrap()).unwrap();
    let (mut stated, mut missed, mut filtered) = (0, Vec::new(), 0);
    for case_line in cases_text.lines() {
        let case: serde_json::Value = serde_json::from_str(case_line).unwrap();
        for document in case["documents"].as_array().unwrap() {
            let text = document["text"].as_str().unwrap();
            for (input_name, value) in document["facts"].as_object().unwrap() {
                let Some(input) = module.variables.iter().find(|input| input.name == *input_name && !input.unit.is_empty()) else { continue };
                stated += 1;
                let offered = candidates(text, input);
                if !offered.contains(&value.as_str().unwrap().to_string()) {
                    missed.push(format!("{} {input_name} {value}: {offered:?}", case["id"]));
                }
                filtered += (offered.len() < numbers_in(text).len() + 1) as usize;
            }
        }
    }
    println!("{stated} stated unit values, {} not among the candidates, {filtered} narrowed by the unit", missed.len());
    assert!(missed.is_empty(), "{missed:#?}");
}
