# 02 — The 8 Patterns, With Your Code

Each pattern: what it is → minimal code from this repo → why it matters → the
follow-up question they'll ask.

---

## 1. Basic LLM call + prompt templates

**Files:** [01_basic_llm.py](../../01_basic_llm.py), [01_basic_llm_google.py](../../01_basic_llm_google.py)

```python
llm = get_openai_llm(temperature=0.7)
prompt = ChatPromptTemplate.from_template("Explain {topic} in one paragraph.")
chain = prompt | llm | StrOutputParser()
chain.invoke({"topic": "vector embeddings"})
```

**Why templates, not f-strings:** the template is a declared interface — it
validates that every variable is supplied, it's reusable across providers, and
it composes into LCEL. f-strings silently interpolate `None`.

**Follow-up: "What does temperature actually do?"**
> Scales the logits before sampling. 0 = pick the argmax every time (near
> deterministic, not guaranteed — batching and float non-associativity still
> introduce jitter). I use `temperature=0` for classifiers and evaluators, and
> 0.7 for generation. In sample 13 the generator runs at 0.7 and the *evaluator*
> at 0 — you want the grader stable across iterations.

---

## 2. Chains / LCEL composition

**Files:** [02_chains_lcel.py](../../02_chains_lcel.py)

```python
chain = prompt | llm | StrOutputParser()      # runnables composed by `|`
```

Everything in LCEL is a `Runnable`: prompts, models, parsers, functions,
retrievers. Composition gives you `.invoke()`, `.batch()`, `.stream()`, and
`.astream()` for free, plus automatic callback propagation — which is exactly
why one Langfuse handler at the top traces every nested step.

**Follow-up: "Why LCEL instead of calling the model directly?"**
> Three concrete things: streaming and batching come free on any composed chain;
> callbacks propagate so tracing is one line at the top rather than per-call;
> and each stage is independently swappable — I swap `get_openai_llm()` for
> `get_google_llm()` and nothing else changes.

---

## 3. Memory / multi-turn chat

**Files:** [03_memory_chat.py](../../03_memory_chat.py)

```python
store: dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

chain_with_history = RunnableWithMessageHistory(chain, get_session_history, ...)
```

**The one insight:** LLMs are stateless. "Memory" is just replaying prior turns
into the next prompt. That means memory costs tokens and grows linearly — the
real engineering problem is *what to drop*: sliding window, summarization, or
vector-retrieved history.

**Follow-up: "How would you scale this to production?"**
> `store` is a dict — fine for a demo, wrong for prod. Swap the factory for
> Redis or Postgres keyed by session. Then add a token budget: keep the last N
> turns verbatim plus a rolling summary of everything older, because context
> windows are finite and cost is linear in tokens. I also pass `session_id`
> through to Langfuse so all turns of a conversation group into one Session view.

---

## 4. Agent + tools (ReAct)

**Files:** [04_agent_tools.py](../../04_agent_tools.py), [10_agentic_rag.py](../../10_agentic_rag.py)

```python
@tool
def calculate(expression: str) -> str:
    """Evaluate a math expression. Examples: "2 + 2", "sqrt(144)", "2 ** 10" """
    try:
        return f"Status: OK\nResult: {_safe_eval(expression)}"
    except Exception as e:
        return (f"Status: ERROR\nError: {e}\n"
                "Next: Check syntax — use operators (+, -, *, /, **) "
                "and functions sqrt(), pow(), abs(), round().")

agent = create_agent(llm, tools=[calculate, get_current_time, word_analyzer],
                     system_prompt="...")
```

**Two deliberate choices to talk about:**

**a) Structured tool observations.** `Status:` / `Result:` / `Next:` — the error
branch tells the model how to recover. A bare `ValueError` traceback gives it
nothing actionable and it retries the same broken input.

**b) AST-safe eval, never raw `eval()`.** [04_agent_tools.py:49-58](../../04_agent_tools.py#L49-L58)
parses to an AST, walks every node against an allowlist, rejects unknown names,
then compiles with `{"__builtins__": {}}`. A calculator tool fed by model output
is an injection sink — `eval("__import__('os').system('rm -rf /')")` is a valid
math expression to a naive tool.

**Follow-up: "How does the LLM know when to call a tool?"**
> The function signature and docstring are serialized into a JSON schema and sent
> as the `tools` parameter. The model emits a structured tool-call with arguments;
> the framework executes it and appends the result as a tool message; the loop
> repeats. So the docstring *is* prompt engineering — vague docstrings are the
> single most common cause of an agent not calling the tool it should.

---

## 5. Routing (LLM classify → deterministic dispatch)

**Files:** [07_langgraph.py](../../07_langgraph.py)

```python
class SupportState(TypedDict):
    query: str; category: str; context: str; response: str

def classify_node(state):        # LLM decides the category
    category = (prompt | llm | StrOutputParser()).invoke({"query": state["query"]})
    ...
    return {"category": category}

def route_by_category(state) -> Literal["technical", "billing", "general"]:
    return state["category"]     # plain Python decides the edge

graph.add_conditional_edges("classify", route_by_category,
    {"technical": "technical", "billing": "billing", "general": "general"})
```

**The pattern worth naming:** LLM for *classification*, code for *control flow*.
One cheap constrained call, then a deterministic branch you can unit-test. Note
the normalization at [07_langgraph.py:69-74](../../07_langgraph.py#L69-L74) —
never trust the model to return exactly one of three tokens; map substrings and
default.

**Nodes return partial state.** `{"category": ...}` merges into the state dict —
you don't return the whole state. That's what makes nodes composable.

**Follow-up: "Why not let one prompt do it all?"**
> Separating classify from respond means each specialist gets a focused system
> prompt, I can route different categories to different models or add a human
> gate on one branch only, and I can measure classification accuracy in isolation.
> One mega-prompt is one number you can't decompose when it regresses.

---

## 6. RAG and Agentic RAG

**Files:** [08_rag.py](../../08_rag.py) (always retrieve) · [10_agentic_rag.py](../../10_agentic_rag.py) (retrieve on demand)

```python
# 08 — classic RAG: split → embed → store → retrieve → stuff → generate
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50,
                                         separators=["\n\n", "\n", ". ", " "])
chunks = splitter.create_documents(DOCUMENTS)
vector_store = InMemoryVectorStore.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})
```

```python
# 10 — agentic RAG: the retriever becomes a tool
@tool
def search_docs(query: str) -> str:
    """Search the knowledge base about LangChain, RAG, agents, embeddings, LangGraph."""
    docs = retriever.invoke(query)
    if not docs:
        return "Status: NO_RESULTS\nSummary: No documents matched.\nNext: Try broader terms."
    return f"Status: OK\nSummary: Found {len(docs)} document(s).\n\n" + ...
```

Sample 10 proves the behaviour with a deliberate control case: *"What is the
capital of France?"* — the agent answers directly, no retrieval. And
*"What are the key components of LangChain and how do agents use tools?"* needs
**multiple** searches, which a single-shot RAG chain cannot do.

**Chunking rationale:** `separators` are tried in order, so it splits on
paragraph → line → sentence → word, preserving semantic units. Overlap (50)
keeps a sentence that straddles a boundary retrievable from either chunk.

**Follow-up: "How do you evaluate a RAG system?"**
> Two halves, measured separately. Retrieval: recall@k and MRR against a labelled
> query→chunk set — if the right chunk isn't in the top k, no prompt fixes it.
> Generation: faithfulness (is every claim supported by retrieved context?) and
> answer relevance. Debug retrieval first; most "hallucination" complaints in RAG
> are retrieval misses. Langfuse datasets are where I'd hold the eval set.

---

## 7. Human-in-the-loop

**Files:** [11_human_in_the_loop.py](../../11_human_in_the_loop.py)

```python
def human_review_node(state: OrderState) -> dict:
    decision = interrupt({                      # pauses the graph, surfaces this
        "action": state["action"],
        "message": f"Agent wants to process a {state['action']}. Approve?",
    })
    return {"approved": decision.get("approved", False)}

checkpointer = InMemorySaver()
app_graph = graph.compile(checkpointer=checkpointer)   # REQUIRED for interrupt

# resume:
for chunk in app_graph.stream(Command(resume={"approved": True}), config, ...):
```

**Mechanically what happens:** `interrupt()` raises a special exception. The
checkpointer persists state at that node, keyed by `thread_id`. The client gets
an `__interrupt__` chunk. Later — different process, hours later — you call with
`Command(resume=value)`, LangGraph loads the checkpoint and the `interrupt()`
call *returns* that value. No polling, no external queue.

**Two design points:**
- Only sensitive actions gate: `is_sensitive = action in ("refund", "cancel")`.
  Status lookups flow straight through. Gate everything and humans stop reading.
- `execute_node` handles the denied case, so `human_review → execute` is an
  unconditional edge. Denial is a *state*, not a separate branch.

**Follow-up: "Why does interrupt need a checkpointer?"**
> Because resume may happen in a different process. Without persisted state
> there's nothing to resume *into* — the graph would have to re-run from START,
> re-doing side effects. `InMemorySaver` is the demo; production uses the
> Postgres or Redis saver so an approval can arrive a day later after a deploy.

---

## 8a. Orchestrator-worker (dynamic parallelism)

**Files:** [12_orchestrator_worker.py](../../12_orchestrator_worker.py)

```python
class ReportState(TypedDict):
    topic: str
    sections: list[Section]
    completed_sections: Annotated[list[str], operator.add]   # reducer
    final_report: str

def assign_workers(state) -> list[Send]:
    return [Send("worker", {"title": s.title, "description": s.description})
            for s in state["sections"]]

graph.add_conditional_edges("orchestrator", assign_workers, ["worker"])
```

**The two mechanisms, and why both are needed:**

1. **`Send(node, payload)`** — dispatches N parallel instances where N is decided
   *at runtime by the LLM*. Fixed parallel nodes can't do this. Each worker gets
   **isolated** state (just its own `title`/`description`), not the full graph
   state — that's what makes them safely concurrent.

2. **`Annotated[list[str], operator.add]`** — the reducer. Without it, N workers
   writing `completed_sections` would clobber each other (last-write-wins, or an
   error). The reducer says "concatenate." This is the part people miss.

**Follow-up: "How do you handle a worker that fails?"**
> Today a raised exception fails the graph. In production I'd have each worker
> catch and return a sentinel — `{"completed_sections": [f"## {title}\n[FAILED: ...]"]}`
> — so the synthesizer sees a partial report instead of nothing, and I'd track a
> parallel `failures` list with its own reducer. Fan-out with no per-branch error
> boundary is a single point of failure multiplied by N.

---

## 8b. Evaluator-optimizer (self-correcting cycle)

**Files:** [13_evaluator_optimizer.py](../../13_evaluator_optimizer.py)

```python
llm      = get_openai_llm(temperature=0.7)   # generator: creative
eval_llm = get_openai_llm(temperature=0)     # evaluator: deterministic

class Evaluation(BaseModel):
    grade: Literal["acceptable", "needs_improvement"]
    feedback: str

MAX_ITERATIONS = 3

def route_after_evaluation(state) -> Literal["generator", "__end__"]:
    if state["grade"] == "acceptable":          return END
    if state["iteration"] >= MAX_ITERATIONS:    return END   # circuit breaker
    return "generator"                                        # cycle back
```

**This is where a graph earns its keep** — a cycle. LCEL is a DAG; it cannot
express "go back." Three things make the loop safe:

- **Structured grading.** `Literal[...]` means the routing decision is a typed
  enum, not string-matching on prose.
- **Iteration cap.** Non-convergence is the default failure mode of any LLM
  loop. `MAX_ITERATIONS` accepts-as-is rather than looping forever.
- **Separate prompts + temperatures.** Generator revises with feedback in
  context; evaluator only grades. Same model, different roles.

**Follow-up: "How do you know the evaluator is any good?"**
> That's the real risk — a bad evaluator is worse than none, because it burns
> iterations and pushes output toward its own bias. Two mitigations. First, label
> a set of known-good and known-bad outputs and measure the evaluator's agreement
> with human labels; treat it as a classifier with precision/recall. Second, where
> the criterion is objectively checkable, don't use an LLM at all — which is
> exactly what `crewai_samples/07_market_digest.py` does: `verify_call()` is pure
> Python, so it's free, deterministic, and can't grade its own homework.
