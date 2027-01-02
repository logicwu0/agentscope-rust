mod checkpoint;

use crate::*;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::sync::Arc;

fn member(name: &str, model: &Arc<MockChatModel>) -> Arc<dyn Agent> {
    Arc::new(
        ReActAgent::from_shared(name, model.clone(), ToolExecutor::new(ToolRegistry::new()))
            .unwrap(),
    )
}

fn group(a: &Arc<MockChatModel>, b: &Arc<MockChatModel>) -> GroupChatPipeline {
    GroupChatPipeline::new(vec![member("writer", a), member("reviewer", b)]).unwrap()
}

fn text(value: &str) -> ChatResponse {
    ChatResponse::completed([ContentBlock::from(value)])
}

fn structured(value: Value) -> ChatResponse {
    ChatResponse::completed([StructuredOutputBlock::complete(json!({}), value)
        .unwrap()
        .into()])
}

fn data(request: &ChatRequest) -> Value {
    let [msg] = &request.messages[..] else {
        panic!("expected one public input")
    };
    assert_eq!(msg.role, Role::User);
    let input = msg.text_content("").unwrap();
    serde_json::from_str(input.split_once('\n').unwrap().1).unwrap()
}

#[tokio::test]
async fn cycles_in_registration_order_with_only_public_content_and_a_fresh_topic() {
    let a = Arc::new(
        MockChatModel::new("writer")
            .with_response(
                ChatResponse::completed([
                    ThinkingBlock::new("SECRET_REASONING").into(),
                    ContentBlock::from("draft"),
                ])
                .with_metadata(
                    [("SECRET_METADATA".into(), json!(true))]
                        .into_iter()
                        .collect(),
                ),
            )
            .with_response(text("revision").with_usage(Usage::new(10, 3)))
            .with_response(text("new")),
    );
    let b = Arc::new(MockChatModel::new("reviewer").with_response(structured(json!({"score":7}))));
    let chat = group(&a, &b);
    let input = Msg::new(
        "SECRET_ID",
        Role::User,
        [
            ThinkingBlock::new("SECRET_THOUGHT").into(),
            ContentBlock::from("review this"),
        ],
    );
    let output = chat.run(input, &RoundRobinSpeakerPolicy, 3).await.unwrap();
    assert_eq!(output.stop, GroupChatStop::TurnLimit);
    assert_eq!(output.message.name, "writer");
    assert_eq!(output.message.text_content("").as_deref(), Some("revision"));
    assert_eq!(output.message.usage, Some(Usage::new(10, 3)));
    let first = json!({"turn":1,"speaker":"writer","text":"draft"});
    let second = json!({"turn":2,"speaker":"reviewer","text":"{\"score\":7}"});
    let calls = a.recorded_requests();
    let reviews = b.recorded_requests();
    assert_eq!(data(&calls[0])["transcript"], json!([]));
    assert_eq!(data(&reviews[0])["transcript"], json!([first]));
    assert_eq!(
        data(&calls[1]),
        json!({
            "topic":"review this","speaker":"writer","turn":3,"max_turns":3,
            "participants":["writer","reviewer"],"transcript":[first,second],
        })
    );
    assert!(
        !serde_json::to_string(&(calls, reviews, output))
            .unwrap()
            .contains("SECRET")
    );
    chat.run(Msg::user("unrelated"), &RoundRobinSpeakerPolicy, 1)
        .await
        .unwrap();
    assert_eq!(data(&a.recorded_requests()[2])["transcript"], json!([]));
    assert_eq!(b.recorded_requests().len(), 1);
}

struct Script;
impl SpeakerSelectionPolicy for Script {
    fn select<'a>(&'a self, ctx: SpeakerSelectionContext<'a>) -> SpeakerSelectionFuture<'a> {
        Box::pin(async move {
            assert_eq!(ctx.participants, ["writer", "reviewer"]);
            assert_eq!(ctx.topic, "test");
            assert_eq!(ctx.turn, ctx.transcript.len() + 1);
            match ctx.transcript {
                [] => Ok(SpeakerDecision::Speak("reviewer".into())),
                [turn] if turn.text == "done" => Ok(SpeakerDecision::Finish),
                [_] => Ok(SpeakerDecision::Speak("writer".into())),
                _ => panic!("decision beyond limit"),
            }
        })
    }
}

#[tokio::test]
async fn custom_policy_can_stop_or_continue_and_is_not_polled_at_the_limit() {
    let a = Arc::new(MockChatModel::new("a").with_response(text("fixed")));
    let b = Arc::new(
        MockChatModel::new("b")
            .with_response(text("done"))
            .with_response(text("revise")),
    );
    let chat = group(&a, &b);
    let first = chat.run(Msg::user("test"), &Script, 4).await.unwrap();
    assert_eq!(first.stop, GroupChatStop::Policy);
    assert_eq!(first.transcript.len(), 1);
    assert!(a.recorded_requests().is_empty());
    let second = chat.run(Msg::user("test"), &Script, 2).await.unwrap();
    assert_eq!(second.stop, GroupChatStop::TurnLimit);
    assert_eq!(second.message.name, "writer");
    assert_eq!(a.recorded_requests().len(), 1);
}

#[tokio::test]
async fn model_moderator_gets_public_transcript_and_stops_without_an_extra_agent_call() {
    let selector = Arc::new(
        MockChatModel::new("moderator")
            .with_response(structured(json!({"speaker":"reviewer"})))
            .with_response(structured(json!({"speaker":null}))),
    );
    let a = Arc::new(MockChatModel::new("unused"));
    let b = Arc::new(
        MockChatModel::new("b").with_response(ChatResponse::completed([
            ThinkingBlock::new("SECRET").into(),
            ContentBlock::from("accepted"),
        ])),
    );
    let policy = ModelSpeakerPolicy::from_shared(selector.clone());
    let out = group(&a, &b)
        .run(Msg::user("topic"), &policy, 3)
        .await
        .unwrap();
    assert_eq!(out.stop, GroupChatStop::Policy);
    assert_eq!(out.message.name, "reviewer");
    assert!(a.recorded_requests().is_empty());
    assert_eq!(b.recorded_requests().len(), 1);
    let calls = selector.recorded_requests();
    assert_eq!(calls.len(), 2);
    assert!(!serde_json::to_string(&calls).unwrap().contains("SECRET"));
    let options = |i: usize| {
        calls[i].structured_output_schema.as_ref().unwrap()["properties"]["speaker"]["enum"].clone()
    };
    assert_eq!(options(0), json!(["writer", "reviewer"]));
    assert_eq!(options(1), json!(["writer", "reviewer", null]));
    let payload: Value =
        serde_json::from_str(&calls[1].messages[1].text_content("").unwrap()).unwrap();
    assert_eq!(payload["transcript"], json!(out.transcript));
}

#[tokio::test]
async fn invalid_configuration_and_model_choices_fail_before_dispatch() {
    let idle = Arc::new(MockChatModel::new("unused"));
    assert!(GroupChatPipeline::new(vec![]).is_err());
    assert!(GroupChatPipeline::new(vec![member("a", &idle), member("a", &idle)]).is_err());
    let chat = group(&idle, &idle);
    let policy = ModelSpeakerPolicy::from_shared(idle.clone());
    for (input, limit, cause) in [
        (" ", 1, GroupChatFailure::EmptyTopic),
        ("topic", 0, GroupChatFailure::InvalidTurnLimit),
    ] {
        assert_eq!(
            chat.run(Msg::user(input), &policy, limit)
                .await
                .unwrap_err()
                .cause,
            cause
        );
    }
    let mut duplicate = StructuredOutputBlock::streaming(json!({})).unwrap();
    duplicate
        .append_output_delta(r#"{"speaker":"writer","speaker":"reviewer"}"#)
        .unwrap();
    duplicate.finish().unwrap();
    for response in [
        text(r#"{"speaker":"writer"}"#),
        structured(json!({"speaker":null})),
        structured(json!({"speaker":"writer","extra":true})),
        structured(json!(["writer"])),
        structured(json!({})),
        ChatResponse::completed([duplicate.into()]),
        ChatResponse::finished(
            structured(json!({"speaker":"writer"})).content,
            FinishReason::Length,
        ),
    ] {
        let selector =
            ModelSpeakerPolicy::new(MockChatModel::new("selector").with_response(response));
        let error = chat.run(Msg::user("test"), &selector, 2).await.unwrap_err();
        assert_eq!(error.cause, GroupChatFailure::InvalidSelection);
    }
    let unknown = ModelSpeakerPolicy::new(
        MockChatModel::new("selector").with_response(structured(json!({"speaker":"Writer"}))),
    );
    assert_eq!(
        chat.run(Msg::user("test"), &unknown, 2)
            .await
            .unwrap_err()
            .cause,
        GroupChatFailure::UnknownSpeaker("Writer".into())
    );
    assert!(idle.recorded_requests().is_empty());
}

#[tokio::test]
async fn invalid_reply_or_agent_error_stops_without_losing_prior_turns() {
    let a = Arc::new(
        MockChatModel::new("a")
            .with_response(text("first"))
            .with_response(text("another")),
    );
    let b = Arc::new(
        MockChatModel::new("b")
            .with_response(ChatResponse::completed([
                ThinkingBlock::new("private").into()
            ]))
            .with_error(ModelError::new("offline")),
    );
    let chat = group(&a, &b);
    for i in 0..2 {
        let error = chat
            .run(Msg::user("topic"), &RoundRobinSpeakerPolicy, 5)
            .await
            .unwrap_err();
        assert_eq!(error.speaker.as_deref(), Some("reviewer"));
        assert_eq!(error.transcript.len(), 1);
        if i == 0 {
            assert_eq!(error.cause, GroupChatFailure::InvalidReply);
        } else {
            assert!(matches!(error.cause, GroupChatFailure::Agent(_)));
        }
    }
    assert_eq!(a.recorded_requests().len(), 2);
    assert_eq!(b.recorded_requests().len(), 2);
}

struct Waiting;
impl SpeakerSelectionPolicy for Waiting {
    fn select<'a>(&'a self, ctx: SpeakerSelectionContext<'a>) -> SpeakerSelectionFuture<'a> {
        Box::pin(async move {
            if ctx.turn == 1 {
                return Ok(SpeakerDecision::Speak("writer".into()));
            }
            std::future::pending().await
        })
    }
}

#[tokio::test]
async fn interrupt_cancels_pending_policy_and_releases_shared_lock() {
    let a = Arc::new(
        MockChatModel::new("a")
            .with_response(text("first"))
            .with_response(text("new")),
    );
    let chat = group(&a, &a);
    let mut run = Box::pin(chat.run(Msg::user("ask"), &Waiting, 3));
    assert!(futures_util::poll!(&mut run).is_pending());
    let other = chat.clone();
    assert!(
        matches!(other.stream(Msg::user("busy"),&Waiting,3).await,Err(e) if e.cause==GroupChatFailure::Busy)
    );
    other.interrupt_handle().interrupt();
    let error = run.await.unwrap_err();
    assert_eq!(error.cause, GroupChatFailure::Interrupted);
    assert_eq!(error.transcript[0].text, "first");
    assert!(
        other
            .run(Msg::user("next"), &RoundRobinSpeakerPolicy, 1)
            .await
            .is_ok()
    );
}

fn streamed(answer: &str) -> Arc<MockChatModel> {
    Arc::new(MockChatModel::new("member").with_stream([
        Ok(ChatEvent::TextDelta {
            block_id: "t".into(),
            delta: answer.into(),
        }),
        Ok(ChatEvent::Finished {
            reason: FinishReason::Completed,
        }),
    ]))
}

#[tokio::test]
async fn lazy_stream_commits_in_order_and_unlocks_before_the_terminal_event() {
    let a = streamed("draft");
    let b = streamed("review");
    let chat = group(&a, &b);
    let mut events = chat
        .stream(Msg::user("topic"), &RoundRobinSpeakerPolicy, 2)
        .await
        .unwrap();
    let mut seen = Vec::new();
    loop {
        let event = events.next().await.unwrap();
        let encoded = serde_json::to_string(&event).unwrap();
        assert_eq!(
            serde_json::from_str::<GroupChatEvent>(&encoded).unwrap(),
            event
        );
        match event {
            GroupChatEvent::SpeakerSelected { turn, .. } => {
                let model = if turn == 1 { &a } else { &b };
                assert!(model.recorded_requests().is_empty());
                seen.push((turn, "selected"));
            }
            GroupChatEvent::Agent {
                turn,
                event: AgentEvent::TextDelta { .. },
                ..
            } => seen.push((turn, "delta")),
            GroupChatEvent::Agent { .. } => {}
            GroupChatEvent::TurnFinished { contribution } => {
                seen.push((contribution.turn, "finished"));
            }
            GroupChatEvent::Finished { output } => {
                assert_eq!(output.message.text_content("").as_deref(), Some("review"));
                assert_eq!(output.transcript.len(), 2);
                break;
            }
            GroupChatEvent::Error { error } => panic!("{error}"),
        }
    }
    assert_eq!(
        seen,
        [
            (1, "selected"),
            (1, "delta"),
            (1, "finished"),
            (2, "selected"),
            (2, "delta"),
            (2, "finished")
        ]
    );
    assert_eq!(
        data(&b.recorded_requests()[0])["transcript"][0]["text"],
        "draft"
    );
    assert!(chat.stream(Msg::user("next"), &Waiting, 1).await.is_ok());
    assert!(events.next().await.is_none());
}

#[tokio::test]
async fn interrupt_after_selection_prevents_dispatch() {
    let idle = streamed("unused");
    let chat = group(&idle, &idle);
    let mut stream = chat
        .stream(Msg::user("topic"), &RoundRobinSpeakerPolicy, 2)
        .await
        .unwrap();
    assert!(matches!(
        stream.next().await,
        Some(GroupChatEvent::SpeakerSelected { turn: 1, .. })
    ));
    chat.interrupt_handle().interrupt();
    assert!(
        matches!(stream.next().await,Some(GroupChatEvent::Error{error}) if error.cause==GroupChatFailure::Interrupted)
    );
    assert!(stream.next().await.is_none());
    assert!(idle.recorded_requests().is_empty());
}

#[tokio::test]
async fn failed_selection_keeps_history_without_repeating_a_speaker() {
    let speaker = Arc::new(MockChatModel::new("writer").with_response(text("draft")));
    let selector = ModelSpeakerPolicy::new(
        MockChatModel::new("moderator")
            .with_response(structured(json!({"speaker":"writer"})))
            .with_error(ModelError::new("offline")),
    );
    let error = group(&speaker, &speaker)
        .run(Msg::user("write"), &selector, 3)
        .await
        .unwrap_err();
    assert!(matches!(error.cause, GroupChatFailure::Selection(_)));
    assert_eq!(error.speaker, None);
    assert_eq!(error.transcript[0].text, "draft");
    assert_eq!(speaker.recorded_requests().len(), 1);
}

#[tokio::test]
async fn failed_stream_is_terminal_and_keeps_only_completed_turns() {
    let a = streamed("draft");
    let b = Arc::new(MockChatModel::new("b").with_stream([
        Ok(ChatEvent::TextDelta {
            block_id: "t".into(),
            delta: "partial".into(),
        }),
        Ok(ChatEvent::Error {
            error: ModelError::new("offline"),
        }),
    ]));
    let chat = group(&a, &b);
    let mut events = chat
        .stream(Msg::user("test"), &RoundRobinSpeakerPolicy, 4)
        .await
        .unwrap();
    let error = loop {
        if let GroupChatEvent::Error { error } = events.next().await.unwrap() {
            break error;
        }
    };
    assert_eq!(error.speaker.as_deref(), Some("reviewer"));
    assert!(matches!(error.cause, GroupChatFailure::Agent(_)));
    assert_eq!(error.transcript.len(), 1);
    assert_eq!(error.transcript[0].text, "draft");
    assert!(events.next().await.is_none());
    assert_eq!(a.recorded_requests().len(), 1);
    assert_eq!(b.recorded_requests().len(), 1);
}
