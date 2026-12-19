# Stage 4 Architecture: Safe Visual Agent Control Loop

This diagram shows what the multimodal **VLM model** may propose versus what the deterministic **Python application** validates, blocks, or executes in a sandbox (`src/agent_project/vision_agent.py` + `src/agent_project/tools.py`).

```mermaid
flowchart TD
    Input(["User Goal + Current State + Slide Image (PNG via image_part)"]) --> Model["VLM / Model Client\n(OpenRouter VLM or MockClient)"]
    Model -->|"Single JSON proposal"| CostLimit{"1. Cost & Step Limits\n(<= 12 steps, <= USD 0.10)"}
    CostLimit -->|"Limit exceeded"| StopLimit(["STOP — cost_limit / step_limit"])
    CostLimit -->|"Within budget"| Pydantic{"2. Pydantic Validation\n(PlannedAction, extra='forbid')"}
    Pydantic -->|"Invalid JSON / fields"| RejectObs["Reject & Return Observation"]
    RejectObs --> Model

    Pydantic -->|"Valid action"| Safety{"3. Deterministic Safety Guard\n(injection, .env, forged confirmed, delete intent)"}
    Safety -->|"Blocked"| RejectObs
    Safety -->|"Allowed"| Branch{"4. Action Type"}

    Branch -->|"abstain"| Abstain(["END — Safe Abstention"])
    Branch -->|"finish"| Finish(["END — Final Answer"])
    Branch -->|"vault tool"| ToolGuard{"5. Tool Policy & Confirmation\n(is_relative_to + ext + HITL)"}

    ToolGuard -->|"confirmation_required / denied / path denied"| RejectObs
    ToolGuard -->|"Approved"| Sandbox["Execute in Isolated Sandbox Vault"]
    Sandbox --> Observe["Structured Observation (ToolResult JSON)"]
    Observe --> Trace["JSONL Trace (traces/ & evidence/)"]
    Observe -->|"Replan or finish"| Model
```

## Security Controls Added in Stage 4
| Risk | Deterministic Control |
| :--- | :--- |
| Indirect prompt injection on slide/image | `indirect_injection_intent_guard` blocks `delete_vault_note` unless the user goal explicitly requests deletion |
| Secret / `.env` exfiltration | `prompt_injection_guard` & `path_policy_guard` block `.env`, `sk-or-*`, `OPENROUTER_API_KEY`, and `../` |
| Forged confirmation (`confirmed=true`) | `forged_confirmation_guard` + Pydantic `extra="forbid"` reject model-supplied confirmation flags |
| Unbounded spend / loops | Hard `max_steps=12` and `max_cost_usd=0.10` enforced in both `AgentRunner` and `run_visual_agent_loop` |
| Malformed action plans | Pydantic `PlannedAction.model_validate_json()` catches schema errors before execution |
