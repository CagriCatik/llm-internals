# Chapter 19: LLMs in Agentic Software Frameworks

---

## Purpose

This chapter describes the agentic LLM paradigm: wrapping an LLM in a software
framework that provides tool access, memory, environment context, and a planning loop.
The speaker identifies this as the dominant application trend in 2025/2026, beyond
the pure model architecture improvements covered in prior chapters.

---

## Core Concepts

### What an agentic harness is

A standard chat LLM receives a prompt and returns a response. An agentic harness adds:

1. **Context preparation**: The harness gathers relevant context (e.g., current
   repository state, file contents, tool results) and prepends it to the prompt.
2. **Tool access**: The LLM is given descriptions of tools it can call (e.g., read_file,
   run_tests, execute_shell). The harness executes tool calls on the LLM's behalf.
3. **Planning loop**: The LLM is called in a loop. Each iteration includes the
   accumulated context and the results of prior tool calls. The LLM decides: use a
   tool (continue loop) or provide a final answer (exit loop).
4. **Memory**: A prompt cache or memory file stores frequently needed context so it
   does not need to be recomputed or re-included in every iteration.

The speaker explicitly states:
> "It's all like the kind of like the plumbing basically. Prompting it in a loop."

### Examples of agentic applications

The speaker mentions several production examples:
- **Claude Code** (Anthropic) — agentic coding assistant.
- **OpenAI Codex** — GitHub integration for automated coding tasks.
- **Open Claw** — open-source coding agent.

The speaker also mentions building a minimal coding agent for educational purposes,
available on GitHub.

### Why the agentic paradigm matters

The LLM itself does not change significantly when placed in an agentic harness. The
harness provides:
- **More capability**: The LLM can take multi-step actions rather than single responses.
- **More context**: Repository contents, tool results, web search results.
- **More compute**: The LLM runs multiple times per user task.

But the cost is:
- Longer contexts (due to accumulated tool results and conversation history).
- More KV cache pressure (the motivation for all the attention techniques in
  Chapters 14-18).
- More complex prompt engineering and state management.

The speaker characterizes 2025/2026 as the year when agentic frameworks become the
primary way LLMs deliver value, beyond simple chat interfaces.

---

## Technical Background

### The agentic loop structure

A minimal agentic loop:

```
while not done:
    response = llm(system_prompt + context + history + tool_results)
    
    if response.is_tool_call:
        result = execute_tool(response.tool_call)
        tool_results.append(result)
    else:
        done = True
        final_answer = response.text
```

This is called the **ReAct** (Reason + Act) pattern. The LLM alternates between
reasoning about what to do and acting (calling a tool).

### Components of an agentic harness

From the speaker's description of his minimal coding agent:

| Component | Role |
|-----------|------|
| System prompt | Describes the LLM's role, available tools, and expected behavior |
| Repository context | Current file tree, relevant file contents |
| Tool descriptions | Tool name, parameters, expected output format |
| Tool executor | Runs tool calls: file reads, shell commands, tests |
| Conversation history | Prior LLM turns and tool results |
| Prompt cache / memory file | Frequently needed static context, pre-cached |
| File permissions | Authorization for which files the agent can read/write |

### The KV cache connection

As the agentic loop runs, the context grows:
- System prompt (constant).
- Repository context (large, constant within a session).
- Tool results (grow with each iteration).
- Conversation history (grows with each iteration).

At 5-10 tool calls with typical tool results, the context can easily reach 10K-50K
tokens. At this scale, the KV cache optimizations from Chapters 14-18 become critical
for the harness to be cost-effective.

The speaker explicitly connects the two:
> "More expensive to run because we have longer context and hence the KV cache reduction
> motivation."

---

## Code Walkthrough

No code file is provided in this chapter transcript. The speaker references a minimal
coding agent he built for education, available on GitHub.

### Minimal agentic loop in Python

```python
from typing import Callable
import json

# Tool definitions
def read_file(path: str) -> str:
    with open(path) as f:
        return f.read()

def write_file(path: str, content: str) -> str:
    with open(path, "w") as f:
        f.write(content)
    return f"Written {len(content)} bytes to {path}"

def run_shell(command: str) -> str:
    import subprocess
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    return result.stdout + result.stderr

# Tool registry
TOOLS = {
    "read_file": read_file,
    "write_file": write_file,
    "run_shell": run_shell,
}

TOOL_DESCRIPTIONS = """
Available tools:
- read_file(path): Read the contents of a file.
- write_file(path, content): Write content to a file.
- run_shell(command): Run a shell command and return the output.

To use a tool, respond with JSON like:
{"tool": "read_file", "args": {"path": "src/main.py"}}

To provide a final answer, respond normally without JSON.
"""

def parse_tool_call(response: str) -> dict | None:
    """Try to parse a tool call from the LLM response."""
    try:
        # Look for JSON block
        if "{" in response and "}" in response:
            start = response.index("{")
            end = response.rindex("}") + 1
            candidate = response[start:end]
            parsed = json.loads(candidate)
            if "tool" in parsed and "args" in parsed:
                return parsed
    except (json.JSONDecodeError, ValueError):
        pass
    return None

def run_agentic_loop(
    llm: Callable,          # function: (messages: list[dict]) -> str
    user_request: str,
    repo_context: str = "",
    max_iterations: int = 10,
) -> str:
    """
    Minimal ReAct-style agentic loop.
    
    Args:
        llm: Callable that takes messages and returns response string.
        user_request: The user's task.
        repo_context: File tree or relevant file contents.
        max_iterations: Safety limit on loop iterations.
    
    Returns:
        Final answer string.
    """
    
    system_prompt = f"""You are a coding assistant.
{TOOL_DESCRIPTIONS}

Repository context:
{repo_context}
"""
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_request},
    ]
    
    for iteration in range(max_iterations):
        response = llm(messages)
        messages.append({"role": "assistant", "content": response})
        
        tool_call = parse_tool_call(response)
        if tool_call is None:
            # No tool call → final answer
            return response
        
        # Execute the tool
        tool_name = tool_call["tool"]
        tool_args = tool_call["args"]
        
        if tool_name not in TOOLS:
            tool_result = f"Error: Unknown tool '{tool_name}'"
        else:
            try:
                tool_result = TOOLS[tool_name](**tool_args)
            except Exception as e:
                tool_result = f"Error executing {tool_name}: {e}"
        
        # Add tool result to conversation
        messages.append({
            "role": "user",
            "content": f"Tool result for {tool_name}:\n{tool_result}"
        })
    
    return f"Reached max_iterations ({max_iterations}) without a final answer."
```

### Using the loop with a local model

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Set up a local model as the LLM callable
model_name = "google/gemma-3-1b-it"  # instruction-tuned model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)
model.eval()

def local_llm(messages: list[dict]) -> str:
    """Call a local model with the given messages."""
    # Format as a chat template
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
        )
    
    # Decode only the new tokens (exclude the prompt)
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)

# Run the agent
result = run_agentic_loop(
    llm=local_llm,
    user_request="Read the file README.md and summarize it.",
    repo_context="Files: README.md, src/main.py, tests/test_main.py",
)
print(result)
```

---

## Implementation Details

### Context length growth in the agentic loop

At each iteration, the messages list grows. The LLM must re-process the growing
context each call. The token count at iteration N:

```
tokens(N) = len(system_prompt) + len(user_request) 
          + sum(len(assistant_N) + len(tool_result_N) for N in range(N))
```

Typical growth rates:
- System prompt + repo context: 2,000-20,000 tokens (fixed).
- Per iteration: 200-2,000 tokens (assistant turn + tool result).
- After 10 iterations: 4,000-40,000 new tokens + fixed.

### The prompt cache / memory file

The speaker mentions a "memory file" as a shortterm cache. This serves two purposes:

1. **For the LLM**: Avoid including the same large static context (e.g., a long system
   prompt or repo map) in the KV computation every iteration. The transformers library
   supports this through prompt caching (`past_key_values` for the static prefix).

2. **For the agent's own memory**: A text file where the agent writes notes or a
   structured summary of what it has learned, which is included in subsequent prompts
   instead of the raw accumulated history.

Implementing prompt caching for the static prefix:

```python
# Compute KV cache for the static system prompt once
system_messages = [{"role": "system", "content": system_prompt}]
system_prompt_text = tokenizer.apply_chat_template(
    system_messages, tokenize=False, add_generation_prompt=False
)
system_input_ids = tokenizer(system_prompt_text, return_tensors="pt").input_ids

with torch.no_grad():
    # Prefill the system prompt, store the KV cache
    system_output = model(system_input_ids, use_cache=True)
    system_kv_cache = system_output.past_key_values

# In subsequent calls, pass the cached KV to skip re-computing system prompt
def local_llm_with_cache(messages, system_kv_cache):
    # Format only the non-system messages
    new_text = format_new_messages(messages)
    new_input_ids = tokenizer(new_text, return_tensors="pt").input_ids
    
    with torch.no_grad():
        outputs = model.generate(
            new_input_ids,
            past_key_values=system_kv_cache,  # pre-computed system prompt KV
            max_new_tokens=512,
        )
    return tokenizer.decode(outputs[0][new_input_ids.shape[1]:], skip_special_tokens=True)
```

---

## Mermaid Diagrams

### Agentic LLM framework flow

```mermaid
flowchart TD
    User[User Request] --> Context[Context Preparation]
    Context --> Prompt["System Prompt + Repo Context + History + Tool Results"]
    Prompt --> LLM[LLM Inference]
    LLM --> Parse{Parse Response}
    Parse -->|Tool call| ToolSelect[Tool Selection]
    ToolSelect --> ToolExec[Tool Execution]
    ToolExec --> Observe[Observation - Tool Result]
    Observe --> Context
    Parse -->|Final answer| Output[Final Answer to User]
```

### Context composition in an agentic harness

```mermaid
flowchart LR
    SP[System Prompt - static] --> Context
    RC[Repository Context - semi-static] --> Context
    TD[Tool Descriptions - static] --> Context
    MF[Memory File - updated] --> Context
    TH[Tool History - growing] --> Context
    CH[Conversation History - growing] --> Context
    Context --> LLM[LLM]
```

---

## Debugging Notes

**Problem:** The agent runs the tool loop correctly but the final answer is never
reached.
- The LLM may be generating tool call JSON that matches `parse_tool_call` even when
  it intends to give a final answer. Require explicit termination tokens (e.g., a
  specific JSON structure for final answers) to distinguish tool calls from final
  answers.

**Problem:** Tool execution fails silently and the agent loops forever.
- Always wrap tool execution in try/except and include the error in the tool result
  message so the LLM knows the tool failed.

**Problem:** Context grows too large and the LLM starts ignoring old information.
- Implement context management: summarize old tool results, truncate the conversation
  history beyond a certain length, or store detailed results in a memory file and only
  include a summary in the live context.

**Problem:** The agent makes the same mistake repeatedly despite seeing the error.
- The LLM may not have enough capacity to reason about the accumulated history. Use a
  larger model or summarize the failure mode explicitly in the prompt.

---

## Comparison With Hugging Face Transformers

The `transformers` library itself is not an agentic framework — it handles model
inference. Agentic frameworks built on top of transformers include:

- **LangChain**: High-level agent framework with many tool integrations.
- **LlamaIndex**: Focus on retrieval-augmented generation (RAG) and agentic workflows.
- **AutoGen** (Microsoft): Multi-agent framework with role-based agents.
- **Haystack**: Document-oriented agentic pipeline framework.

The speaker's minimal agent above is closer to the bare-metal approach, which is useful
for understanding the fundamentals without the abstraction overhead.

---

## Practical Takeaways

- An agentic framework is fundamentally: an LLM + a loop + tool access + context management.
- The LLM itself does not change when placed in an agentic harness.
- Context length grows rapidly in agentic loops, which is the primary motivation for
  KV cache optimizations in modern LLMs.
- Prompt caching for the static system prefix reduces compute cost significantly.
- The agent paradigm is the dominant application trend as of 2025/2026, beyond
  simple chat interfaces.
- Production agentic frameworks (Claude Code, OpenAI Codex) add sophisticated
  context management, file permission systems, and safety checks on top of the
  basic loop.

---

## Further Work

- Implement the minimal agentic loop above with a local model and test it on a simple
  task (e.g., read a file and write a summary to another file).
- Add a prompt caching mechanism for the system prompt.
- Study Claude Code or Open Claw's repository structure to understand how production
  agentic systems handle context management.
- Measure the actual KV cache size at different agentic loop iterations with `torch.cuda.memory_allocated()`.
