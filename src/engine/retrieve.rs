//! The retrieval producer's interface: passages for a missing input, which the data pipe then reads. Values found
//! this way enter the claim log at `Priority::Retrieved`, below what the user states.
use std::collections::BTreeSet;
use std::path::Path;
use crate::error::Result;

#[derive(Clone, Debug, PartialEq)]
pub struct Passage {
    /// the document the passage comes from, the producer named in the log
    pub source: String,
    pub text: String,
}

pub trait Retriever {
    /// At most `limit` passages for `query`, best first.
    fn retrieve(&self, query: &str, limit: usize) -> Vec<Passage>;
}

/// Every paragraph (blank-line separated) of the `.txt` files in a directory, ranked by the query words it contains.
pub struct DirectoryRetriever {
    passages: Vec<Passage>,
}

fn content_words(text: &str) -> BTreeSet<String> {
    text.split(|character: char| !character.is_alphanumeric()).filter(|word| word.len() >= 3).map(str::to_lowercase).collect()
}

impl DirectoryRetriever {
    pub fn new(directory: &Path) -> Result<Self> {
        let mut paths: Vec<_> = std::fs::read_dir(directory)?.filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().is_some_and(|extension| extension == "txt")).collect();
        paths.sort();
        let mut passages = Vec::new();
        for path in paths {
            let source = path.file_name().map_or(String::new(), |file_name| file_name.to_string_lossy().to_string());
            for paragraph in std::fs::read_to_string(&path)?.split("\n\n") {
                if !paragraph.trim().is_empty() {
                    passages.push(Passage { source: source.clone(), text: paragraph.trim().to_string() });
                }
            }
        }
        Ok(DirectoryRetriever { passages })
    }
}

impl Retriever for DirectoryRetriever {
    fn retrieve(&self, query: &str, limit: usize) -> Vec<Passage> {
        let query_words = content_words(query);
        let mut scored: Vec<(usize, usize)> = (0..self.passages.len())
            .map(|passage_index| (content_words(&self.passages[passage_index].text).intersection(&query_words).count(), passage_index))
            .filter(|&(shared_words, _)| shared_words > 0)
            .collect();
        scored.sort_by(|first, second| second.0.cmp(&first.0).then(first.1.cmp(&second.1)));
        scored.into_iter().take(limit).map(|(_, passage_index)| self.passages[passage_index].clone()).collect()
    }
}
