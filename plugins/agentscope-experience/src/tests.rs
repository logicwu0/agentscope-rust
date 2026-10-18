use super::*;
use agentscope::{
    ChatResponse, ContentBlock, InMemoryMemory, Memory, MockChatModel, Msg, ReActAgent,
    ToolExecutor, ToolRegistry,
};
use std::sync::Arc;

fn entry(keywords: &[&str], text: &str) -> Experience {
    Experience {
        keywords: keywords.iter().map(|s| (*s).into()).collect(),
        text: text.into(),
    }
}

#[test]
fn ranks_distinct_keywords_and_preserves_ties() {
    let recall = KeywordExperienceRecall::new(
        vec![
            entry(&[" page ", "PAGE", ""], "one"),
            entry(&["page", "count"], "two"),
            entry(&["page"], "three"),
        ],
        2,
    );
    let results = recall.retrieve("COUNT every PAGE page");
    assert_eq!(
        results.iter().map(|e| e.text.as_str()).collect::<Vec<_>>(),
        ["two", "one"]
    );
}

#[test]
fn handles_empty_no_match_and_chinese_substrings() {
    let entries = vec![
        entry(&["分页"], "遍历所有分页"),
        entry(&["分页"], "  "),
        entry(&[""], "ignored"),
    ];
    let recall = KeywordExperienceRecall::new(entries.clone(), 10);
    assert_eq!(recall.retrieve("如何统计分页结果").len(), 1);
    assert!(recall.retrieve("unrelated").is_empty());
    assert!(recall.retrieve(" ").is_empty());
    assert!(
        KeywordExperienceRecall::new(entries, 0)
            .retrieve("分页")
            .is_empty()
    );
    assert!(
        KeywordExperienceRecall::new(vec![], 1)
            .retrieve("分页")
            .is_empty()
    );
}

#[tokio::test]
async fn uses_latest_user_text_not_system_assistant_or_previous_task() {
    let recall = KeywordExperienceRecall::new(vec![entry(&["page"], "all pages")], 1);
    for messages in [
        vec![],
        vec![Msg::system("page"), Msg::assistant("a", "page")],
        vec![Msg::user("page"), Msg::user("unrelated")],
    ] {
        assert!(
            recall
                .augment(ContextInput {
                    agent_name: "a",
                    step: 1,
                    messages: &messages
                })
                .await
                .unwrap()
                .is_empty()
        );
    }
}

#[tokio::test]
async fn react_injects_matching_reference_without_persisting_it() {
    let model = Arc::new(
        MockChatModel::new("offline")
            .with_response(ChatResponse::completed([ContentBlock::from("done")])),
    );
    let memory = Arc::new(InMemoryMemory::new());
    let agent = ReActAgent::from_shared(
        "test",
        model.clone(),
        ToolExecutor::new(ToolRegistry::new()),
    )
    .unwrap()
    .with_shared_memory(memory.clone())
    .with_context_augmenter(KeywordExperienceRecall::new(
        vec![entry(&["page"], "RECALL: inspect all pages")],
        1,
    ));
    agent.reply(Msg::user("count page results")).await.unwrap();
    let requests = model.recorded_requests();
    assert!(
        requests[0]
            .messages
            .iter()
            .any(|m| m.text_content("").unwrap_or_default().contains("RECALL:"))
    );
    assert!(
        !memory
            .messages()
            .await
            .unwrap()
            .iter()
            .any(|m| m.text_content("").unwrap_or_default().contains("RECALL:"))
    );
}
