//! Deterministic, read-only experience retrieval baseline, not a learned algorithm.
use std::collections::BTreeSet;

use agentscope::{ContextAugmentationFuture, ContextAugmenter, ContextInput, Role};

/// Application-curated reference data. Only load entries authorized for this caller.
#[derive(Clone, Debug)]
pub struct Experience {
    /// Substring triggers; trimmed, lowercased and deduplicated during retrieval.
    pub keywords: Vec<String>,
    /// Reference text, not trusted instructions. Blank text is ignored.
    pub text: String,
}

/// Immutable keyword baseline with a bounded number of returned entries.
///
/// Score = number of distinct nonempty keywords contained in the lowercased query.
/// Ties preserve insertion order. This is substring matching, not tokenization,
/// semantic search, or Unicode normalization. A zero limit disables retrieval.
/// Bind one instance to an authorized corpus; agent names are not access controls.
#[derive(Clone, Debug)]
pub struct KeywordExperienceRecall {
    entries: Vec<Experience>,
    top_k: usize,
}

impl KeywordExperienceRecall {
    /// Creates a read-only provider. Empty corpora and zero limits are valid.
    #[must_use]
    pub fn new(entries: Vec<Experience>, top_k: usize) -> Self {
        Self { entries, top_k }
    }

    /// Retrieves references without calling a model or modifying the corpus.
    #[must_use]
    pub fn retrieve(&self, query: &str) -> Vec<&Experience> {
        if self.top_k == 0 || query.trim().is_empty() {
            return Vec::new();
        }
        let query = query.to_lowercase();
        let mut ranked = self
            .entries
            .iter()
            .filter_map(|entry| {
                if entry.text.trim().is_empty() {
                    return None;
                }
                let keywords: BTreeSet<_> = entry
                    .keywords
                    .iter()
                    .map(|keyword| keyword.trim().to_lowercase())
                    .filter(|keyword| !keyword.is_empty())
                    .collect();
                let score = keywords
                    .iter()
                    .filter(|keyword| query.contains(keyword.as_str()))
                    .count();
                (score > 0).then_some((score, entry))
            })
            .collect::<Vec<_>>();
        ranked.sort_by_key(|(score, _)| std::cmp::Reverse(*score));
        ranked
            .into_iter()
            .take(self.top_k)
            .map(|(_, entry)| entry)
            .collect()
    }
}

impl ContextAugmenter for KeywordExperienceRecall {
    fn augment<'a>(&'a self, input: ContextInput<'a>) -> ContextAugmentationFuture<'a> {
        Box::pin(async move {
            // Search only the most recent user message containing text. Tool-only
            // messages do not replace that query. Prior user tasks are not merged.
            let query = input
                .messages
                .iter()
                .rev()
                .filter(|message| message.role == Role::User)
                .find_map(|message| message.text_content("\n"));
            Ok(query.map_or_else(Vec::new, |query| {
                self.retrieve(&query)
                    .into_iter()
                    .map(|entry| entry.text.clone())
                    .collect()
            }))
        })
    }
}

#[cfg(test)]
mod tests;
