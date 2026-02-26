# How the Coding Agent Works — Pseudocode Walkthrough

This document explains the full lifecycle of the pi coding agent, from user
input to tool execution and back, using pseudocode derived from the actual
implementation.

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│  CLI / Web UI / RPC                                     │
│  (user input, rendering)                                │
└────────────────┬────────────────────────────────────────┘
                 │
┌────────────────▼────────────────────────────────────────┐
│  AgentSession                                           │
│  (system prompt, extensions, tools, compaction,         │
│   session persistence, model selection)                 │
└────────────────┬────────────────────────────────────────┘
                 │
┌────────────────▼────────────────────────────────────────┐
│  Agent                                                  │
│  (stateful wrapper: messages, streaming state,          │
│   steering queue, follow-up queue, event emitter)       │
└────────────────┬────────────────────────────────────────┘
                 │
┌────────────────▼────────────────────────────────────────┐
│  agentLoop / runLoop                                    │
│  (core loop: LLM call → tool execution → repeat)       │
└────────────────┬────────────────────────────────────────┘
                 │
┌────────────────▼────────────────────────────────────────┐
│  LLM Provider (Anthropic, OpenAI, Google, etc.)         │
│  (streaming API call, returns EventStream of deltas)    │
└─────────────────────────────────────────────────────────┘
```

---

## 2. The EventStream Primitive

Everything is built on a single async primitive that enables streaming with
backpressure:

```
class EventStream<Event, Result>:
    queue: Event[]            // buffered events not yet consumed
    waiters: Resolver[]       // consumers waiting for next event
    done: bool
    finalResult: Promise<R>

    push(event):
        if done: return
        if event signals completion:
            done = true
            resolve finalResult
        if a consumer is waiting:
            hand event directly to consumer
        else:
            buffer event in queue

    end(result):
        done = true
        resolve finalResult
        wake all waiting consumers with "done"

    async iterate():          // async for-of
        loop:
            if queue has items: yield queue.shift()
            else if done: return
            else: await next push, yield it
```

This powers both LLM response streaming (text/tool-call deltas) and the
agent loop itself (agent events consumed by the UI).

---

## 3. The Agent Class (Stateful Wrapper)

The `Agent` class holds all mutable state and provides the public API.

```
class Agent:
    state:
        systemPrompt: string
        model: Model
        thinkingLevel: "off" | "low" | "medium" | "high"
        tools: AgentTool[]
        messages: AgentMessage[]    // full conversation history
        isStreaming: bool
        streamMessage: AgentMessage | null  // partial message being streamed
        pendingToolCalls: Set<string>
        error: string | null

    steeringQueue: AgentMessage[]   // interrupt messages from user mid-run
    followUpQueue: AgentMessage[]   // messages queued for after agent finishes
    listeners: Set<(event) -> void> // UI subscribers
    abortController: AbortController

    prompt(input):
        if isStreaming: throw "already running"

        messages = normalize input to AgentMessage[]
        _runLoop(messages)

    steer(message):
        // Queue a message to interrupt the agent between tool calls.
        // The agent checks for steering after each tool execution.
        steeringQueue.push(message)

    followUp(message):
        // Queue a message for after the agent would normally stop.
        followUpQueue.push(message)

    abort():
        abortController.abort()
```

---

## 4. The Core Agent Loop

This is the heart of the system. It is a **nested loop** with two levels:

```
function runLoop(context, newMessages, config, signal, stream):
    pendingMessages = config.getSteeringMessages()  // check on entry

    // ═══════════════════════════════════════════════════════════
    // OUTER LOOP: keeps agent alive for follow-up messages
    // ═══════════════════════════════════════════════════════════
    loop:
        hasMoreToolCalls = true

        // ═══════════════════════════════════════════════════════
        // INNER LOOP: process LLM turns until no more tool calls
        // ═══════════════════════════════════════════════════════
        while hasMoreToolCalls OR pendingMessages is not empty:

            emit turn_start

            // ── Step 1: Inject any pending steering/follow-up messages ──
            if pendingMessages is not empty:
                for each msg in pendingMessages:
                    emit message_start, message_end
                    append msg to context
                pendingMessages = []

            // ── Step 2: Call the LLM ────────────────────────────
            assistantMessage = streamAssistantResponse(context, config)
            //   (details in §5 below)

            if assistantMessage.stopReason is "error" or "aborted":
                emit turn_end, agent_end
                return

            // ── Step 3: Execute tool calls sequentially ─────────
            toolCalls = assistantMessage.content.filter(type == "toolCall")
            hasMoreToolCalls = toolCalls is not empty

            if hasMoreToolCalls:
                toolResults, steeringMsgs = executeToolCalls(tools, assistantMessage)
                //   (details in §6 below)
                append all toolResults to context

            emit turn_end

            // ── Step 4: Check for steering messages ─────────────
            if steeringMsgs from tool execution:
                pendingMessages = steeringMsgs
            else:
                pendingMessages = config.getSteeringMessages()

        // ── Inner loop done: agent has no more work ─────────────

        // ── Step 5: Check for follow-up messages ────────────────
        followUps = config.getFollowUpMessages()
        if followUps is not empty:
            pendingMessages = followUps
            continue outer loop     // agent keeps running

        // No follow-ups → agent is done
        break

    emit agent_end
    stream.end(newMessages)
```

**Key insight:** The inner loop handles the LLM→tool→LLM cycle. The outer
loop keeps the agent alive when the user queues follow-up messages while the
agent was working. Steering messages interrupt *during* a run; follow-ups
extend it *after*.

---

## 5. Streaming an LLM Response

Each LLM call goes through a two-stage message transformation pipeline before
hitting the provider API:

```
function streamAssistantResponse(context, config):

    // ── Stage 1: Transform context (AgentMessage[] → AgentMessage[]) ──
    // Optional. Used for context pruning, injecting external info, etc.
    messages = context.messages
    if config.transformContext:
        messages = config.transformContext(messages)

    // ── Stage 2: Convert to LLM format (AgentMessage[] → Message[]) ──
    // Filters out custom/UI-only messages, converts app types to text.
    llmMessages = config.convertToLlm(messages)

    // ── Stage 3: Build final LLM context ──
    llmContext = {
        systemPrompt: context.systemPrompt,
        messages: llmMessages,
        tools: context.tools        // JSON Schema tool definitions
    }

    // ── Stage 4: Resolve API key (may be a short-lived OAuth token) ──
    apiKey = config.getApiKey(model.provider) OR config.apiKey

    // ── Stage 5: Stream from provider ──
    responseStream = provider.streamSimple(model, llmContext, { apiKey, signal })

    // ── Stage 6: Forward streaming deltas to the agent event stream ──
    for each event in responseStream:
        match event.type:
            "start":
                partialMessage = event.partial
                append partialMessage to context.messages
                emit message_start

            "text_delta", "thinking_delta", "toolcall_delta", ...:
                update partialMessage in-place
                emit message_update   // UI renders partial text/tool args

            "done" | "error":
                finalMessage = await responseStream.result()
                replace partial with finalMessage in context
                emit message_end
                return finalMessage
```

**Key insight:** `AgentMessage` is a superset of what the LLM sees. Apps can
add custom message types (via TypeScript declaration merging) that carry UI
state, execution logs, etc. The `convertToLlm` boundary ensures only
LLM-compatible messages reach the provider.

---

## 6. Tool Execution

Tools are executed **sequentially** (not in parallel), with steering checks
between each one:

```
function executeToolCalls(tools, assistantMessage, signal, stream, getSteeringMessages):
    toolCalls = assistantMessage.content.filter(type == "toolCall")
    results = []

    for i, toolCall in enumerate(toolCalls):
        tool = tools.find(name == toolCall.name)
        emit tool_execution_start

        try:
            if not tool: throw "Tool not found"

            // Validate arguments against JSON Schema
            validatedArgs = validateToolArguments(tool, toolCall)

            // Execute with streaming progress updates
            result = tool.execute(
                toolCall.id,
                validatedArgs,
                signal,
                onUpdate: (partial) -> emit tool_execution_update
            )
        catch error:
            result = { content: [{ type: "text", text: error.message }] }
            isError = true

        emit tool_execution_end
        results.push(asToolResultMessage(result))
        emit message_start, message_end    // for the tool result

        // ── Check for steering: did the user type something? ──
        if getSteeringMessages:
            steering = getSteeringMessages()
            if steering is not empty:
                // Skip remaining tool calls
                for each remaining toolCall:
                    results.push(skippedResult("Skipped due to queued user message"))
                return { results, steeringMessages: steering }

    return { results, steeringMessages: none }
```

**Key insight:** After each tool execution, the loop checks whether the user
has sent a new message (steering). If so, remaining tool calls are skipped
with an error marker, and the user's message is injected into context so the
LLM addresses it on the next turn.

---

## 7. Tool Definition

Each tool is a self-contained unit with a JSON Schema for parameters and an
async execute function:

```
interface AgentTool:
    name: string                // e.g., "Bash", "Read", "Edit"
    label: string               // human-readable, for UI
    description: string         // included in LLM system context
    parameters: JSONSchema      // validated before execution
    execute(toolCallId, params, signal, onUpdate) -> AgentToolResult:
        // params are validated against the schema
        // signal allows cancellation
        // onUpdate streams partial results to UI
        return { content: [...], details: {...} }
```

---

## 8. Message Types and Extensibility

The message system uses TypeScript declaration merging to allow apps to add
custom message types without modifying the core:

```
// Core LLM types (from the ai package):
type Message = UserMessage | AssistantMessage | ToolResultMessage

// Agent extends this with custom app messages:
type AgentMessage = Message | CustomAgentMessages[keyof CustomAgentMessages]

// Apps extend via declaration merging:
interface CustomAgentMessages:
    bashExecution: BashExecutionMessage    // shell command output
    compaction: CompactionSummaryMessage   // context window summary
    // ... any app-specific types
```

The `convertToLlm` function at the LLM call boundary is responsible for
filtering/converting these back to something the LLM can understand.

---

## 9. The Agent Class: _runLoop Method

This ties the Agent wrapper to the core loop:

```
Agent._runLoop(messages, options):
    abortController = new AbortController()
    state.isStreaming = true
    state.error = null

    context = {
        systemPrompt: state.systemPrompt,
        messages: copy of state.messages,
        tools: state.tools
    }

    config = {
        model: state.model,
        reasoning: state.thinkingLevel,
        convertToLlm: this.convertToLlm,
        transformContext: this.transformContext,
        getApiKey: this.getApiKey,

        getSteeringMessages: () ->
            return dequeue from steeringQueue (one-at-a-time or all)

        getFollowUpMessages: () ->
            return dequeue from followUpQueue (one-at-a-time or all)
    }

    // Start the loop (returns an EventStream)
    if messages provided:
        eventStream = agentLoop(messages, context, config, signal)
    else:
        eventStream = agentLoopContinue(context, config, signal)

    // Consume events, update state, notify listeners
    for each event in eventStream:
        match event.type:
            message_start:  state.streamMessage = event.message
            message_update: state.streamMessage = event.message
            message_end:    state.streamMessage = null
                            state.messages.push(event.message)
            tool_execution_start:  state.pendingToolCalls.add(id)
            tool_execution_end:    state.pendingToolCalls.delete(id)
            agent_end:             state.isStreaming = false

        // Forward to all subscribers (UI, persistence, extensions)
        for listener in listeners:
            listener(event)
```

---

## 10. AgentSession: Application Layer

Above `Agent` sits `AgentSession`, which adds application-level concerns:

```
class AgentSession:
    agent: Agent
    sessionManager: SessionManager       // persistence, branching
    extensionRunner: ExtensionRunner     // hooks for plugins
    resourceLoader: ResourceLoader       // system prompt fragments
    modelRegistry: ModelRegistry         // available models
    settingsManager: SettingsManager     // user preferences

    prompt(text, images):
        // 1. Run input extensions (can modify/reject the message)
        text = extensionRunner.runInputHook(text)

        // 2. Build system prompt from fragments
        systemPrompt = buildSystemPrompt(
            resourceLoader.getResources(),
            extensionRunner.getContextBlocks(),
            settingsManager.getSettings()
        )
        agent.setSystemPrompt(systemPrompt)

        // 3. Send to agent
        agent.prompt(text, images)

        // 4. On agent events, run extension hooks
        agent.subscribe(event ->
            if event.type == "turn_end":
                extensionRunner.runTurnEndHook(event)
                sessionManager.persist(agent.state.messages)
                if shouldCompact(agent.state.messages):
                    compact(agent)   // summarize old context
        )
```

---

## 11. Extensions System

Extensions are hooks that run at strategic points in the agent lifecycle:

```
ExtensionRunner hooks:
    input(text)              -> modified text or rejection
    before_agent_start()     -> inject messages, modify prompt
    context(messages)        -> transform before LLM call
    tool_result(name, result)-> post-process tool output
    turn_end(event)          -> react to completed turn

Extensions can also:
    - Register slash commands (e.g., /compact, /model)
    - Register additional tools
    - Provide UI context blocks for the system prompt
```

---

## 12. Full Request Lifecycle (End to End)

```
User types "fix the bug in auth.ts" in the CLI

1. CLI captures input
2. AgentSession.prompt("fix the bug in auth.ts")
3.   → Extensions input hook runs (may modify text)
4.   → System prompt is rebuilt with latest context
5.   → Agent.prompt(userMessage)
6.     → _runLoop starts, creates AbortController
7.     → agentLoop(userMessage, context, config) returns EventStream
8.
9.     ┌─ OUTER LOOP ──────────────────────────────────────────┐
10.    │                                                        │
11.    │  ┌─ INNER LOOP ────────────────────────────────────┐   │
12.    │  │                                                  │   │
13.    │  │  streamAssistantResponse():                      │   │
14.    │  │    transformContext → convertToLlm → API call    │   │
15.    │  │    stream deltas → emit message events           │   │
16.    │  │                                                  │   │
17.    │  │  LLM responds: "I'll read auth.ts first"        │   │
18.    │  │    + toolCall: Read({ path: "auth.ts" })         │   │
19.    │  │                                                  │   │
20.    │  │  executeToolCalls():                             │   │
21.    │  │    Read tool executes → returns file contents    │   │
22.    │  │    check steering → none                         │   │
23.    │  │                                                  │   │
24.    │  │  emit turn_end                                   │   │
25.    │  │  hasMoreToolCalls = true → loop again            │   │
26.    │  │                                                  │   │
27.    │  │  streamAssistantResponse():                      │   │
28.    │  │    LLM sees file, responds: "Found the bug"     │   │
29.    │  │    + toolCall: Edit({ path: "auth.ts", ... })    │   │
30.    │  │                                                  │   │
31.    │  │  executeToolCalls():                             │   │
32.    │  │    Edit tool executes → file modified            │   │
33.    │  │    check steering → none                         │   │
34.    │  │                                                  │   │
35.    │  │  emit turn_end                                   │   │
36.    │  │  hasMoreToolCalls = true → loop again            │   │
37.    │  │                                                  │   │
38.    │  │  streamAssistantResponse():                      │   │
39.    │  │    LLM responds: "Fixed. The issue was..."      │   │
40.    │  │    (no tool calls)                               │   │
41.    │  │                                                  │   │
42.    │  │  hasMoreToolCalls = false → exit inner loop      │   │
43.    │  └─────────────────────────────────────────────────┘   │
44.    │                                                        │
45.    │  Check follow-up queue → empty → exit outer loop       │
46.    └────────────────────────────────────────────────────────┘
47.
48.    emit agent_end
49.    state.isStreaming = false
50.
51. CLI renders final response to terminal
52. Session is persisted to disk
```

---

## 13. Key Design Principles

1. **Streaming-first**: Every layer uses `EventStream` — from LLM token
   deltas to agent lifecycle events. The UI never blocks waiting for a
   complete response.

2. **Boundary conversion**: `AgentMessage` is the internal currency.
   `convertToLlm()` is the only place where messages are filtered/transformed
   for the LLM. This keeps the core loop provider-agnostic.

3. **Sequential tool execution with interruptibility**: Tools run one at a
   time. Between each, the loop checks for steering messages. This lets users
   redirect the agent mid-task without waiting for all tools to finish.

4. **Two-level looping**: The inner loop handles the LLM↔tool cycle. The
   outer loop handles follow-ups. This separation keeps the common case
   (inner loop only) simple while supporting complex interactions.

5. **Extensibility without modification**: TypeScript declaration merging
   for custom message types. Extension hooks at every lifecycle point.
   Provider registry for any LLM backend.

6. **Stateful Agent, functional loop**: The `Agent` class owns mutable state.
   The `agentLoop` function is pure — it takes context in and emits events
   out. This makes the loop testable and the agent inspectable.

---

## 14. Tools vs MCP vs Skills — Three Extension Mechanisms

The agent has three distinct mechanisms for extending its capabilities. They
differ fundamentally in *who invokes them*, *how they reach the LLM*, and
*what they can do*.

```
┌──────────────────────────────────────────────────────────────────────┐
│                       What the LLM sees                              │
│                                                                      │
│  System prompt:                                                      │
│    - Core tool descriptions (Read, Edit, Bash, Write)                │
│    - Skill catalog (name + description only, lightweight)            │
│    - (Extension tool descriptions are NOT in system prompt)          │
│                                                                      │
│  Tool list (JSON Schema, passed with every API call):                │
│    - Core tools: Read, Edit, Bash, Write                             │
│    - Extension tools: any registered via pi.registerTool()           │
│    - MCP tools: any registered via an MCP adapter extension          │
│    - All look identical to the LLM — same schema format              │
│                                                                      │
│  Messages:                                                           │
│    - Skill content appears as a user message (XML block)             │
│    - Tool results appear as toolResult messages                      │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 15. Built-in (Core) Tools

Core tools are compiled into the agent. They implement `AgentTool` directly.

```
// Defined in packages/coding-agent/src/core/tools/

Core tools: Read, Edit, Write, Bash (coding mode)
             Read, Grep, Find, Ls   (read-only mode)

interface AgentTool:
    name: "Read"
    label: "Read File"
    description: "Reads a file from disk..."
    parameters: TypeBox JSON Schema          // e.g., Type.Object({ path: Type.String() })
    execute(id, params, signal, onUpdate):
        // Direct function call — runs in the same process
        return { content: [...], details: { truncated, lineCount, ... } }
```

**How they reach the LLM:**

```
// At build time:
_baseToolRegistry = Map { "read" → ReadTool, "bash" → BashTool, ... }

// When building the system prompt:
systemPromptToolNames = activeToolNames.filter(name → _baseToolRegistry.has(name))
//  ↑ Only core tools get descriptions in the system prompt

// When calling the LLM:
agent.setTools(allActiveTools)  // core + extension + MCP — all in the tool list
```

Each provider converts the tool list to its native format:

```
// Anthropic:
convertTools(tools) → tools.map(t → {
    name: t.name,
    description: t.description,
    input_schema: { type: "object", properties: t.parameters.properties, required: t.parameters.required }
})

// OpenAI:
convertResponsesTools(tools) → tools.map(t → {
    type: "function",
    name: t.name,
    description: t.description,
    parameters: t.parameters    // JSON Schema passed directly
})

// Google:
convertTools(tools) → [{ functionDeclarations: tools.map(t → {
    name: t.name,
    description: t.description,
    parameters: t.parameters    // as Google Schema type
}) }]
```

**Key point:** The LLM provider converts the *same* `Tool[]` array to
provider-specific formats. The LLM never knows whether a tool is built-in,
from an extension, or from MCP — they all arrive as identical JSON Schema
function definitions.

---

## 16. Extension Tools

Extensions register tools via the `pi.registerTool()` API. These are
user-defined functions loaded from extension files.

```
// Extension file: ~/.pi/agent/extensions/my-tool.ts
export default function(pi) {
    pi.registerTool({
        name: "my_database_query",
        label: "Database Query",
        description: "Runs a SQL query against the dev database",
        parameters: Type.Object({
            query: Type.String({ description: "SQL query to execute" })
        }),
        async execute(toolCallId, params, signal, onUpdate, ctx) {
            const result = await db.query(params.query)
            return {
                content: [{ type: "text", text: JSON.stringify(result) }],
                details: { rowCount: result.length }
            }
        }
    })
}
```

**How extension tools differ from core tools:**

```
// 1. Discovery: loaded from extension directories at startup
extensions = discoverAndLoadExtensions(
    globalDir:   ~/.pi/agent/extensions/
    projectDir:  .pi/extensions/
    packages:    settings.packages (npm/git)
)

// 2. Wrapping: extension tools get an ExtensionContext injected
function wrapRegisteredTool(registered, runner) → AgentTool:
    return {
        ...registered.definition,
        execute(id, params, signal, onUpdate):
            ctx = runner.createContext()     // provides session state, actions
            return registered.definition.execute(id, params, signal, onUpdate, ctx)
    }

// 3. Event interception: ALL tools (core + extension) get wrapped
function wrapToolWithExtensions(tool, runner) → AgentTool:
    return {
        ...tool,
        execute(id, params, signal, onUpdate):
            // BEFORE: emit tool_call event — extensions can BLOCK
            callResult = runner.emitToolCall({ toolName, toolCallId, input })
            if callResult.block:
                throw "Blocked by extension: " + callResult.reason

            // EXECUTE the actual tool
            result = tool.execute(id, params, signal, onUpdate)

            // AFTER: emit tool_result event — extensions can MODIFY result
            modifiedResult = runner.emitToolResult({ toolName, content, details })
            return modifiedResult ?? result
    }

// 4. System prompt: extension tools are NOT mentioned in system prompt
//    They appear ONLY in the tool list passed with each API call.
systemPromptToolNames = activeToolNames.filter(name → _baseToolRegistry.has(name))
//                                                     ↑ only core tools
```

**Why extension tools aren't in the system prompt:** The system prompt is a
fixed string rebuilt infrequently. Tool descriptions in the API tool list are
always visible to the model. Putting extension tools in *both* places would
waste context tokens. Core tools get system prompt mentions because their
descriptions include usage guidance beyond what fits in a JSON Schema.

---

## 17. MCP (Model Context Protocol) — Not Built-in, Added via Extensions

pi-mono explicitly does **not** include native MCP support. Instead, MCP
would be added as an extension that bridges MCP servers to the extension tool
API.

```
// Hypothetical MCP adapter extension (e.g., npm:pi-mcp-adapter)
export default function(pi) {

    // 1. Read MCP server config (from settings or environment)
    mcpServers = loadMcpConfig()

    // 2. Connect to each MCP server (stdio, SSE, or streamable HTTP)
    for server in mcpServers:
        client = new McpClient(server.transport)
        await client.connect()

        // 3. Discover tools from the MCP server
        mcpTools = await client.listTools()

        // 4. Register each MCP tool as a regular extension tool
        for mcpTool in mcpTools:
            pi.registerTool({
                name: mcpTool.name,
                description: mcpTool.description,
                parameters: mcpTool.inputSchema,    // MCP uses JSON Schema natively

                async execute(toolCallId, params, signal, onUpdate, ctx):
                    // 5. Forward the call over MCP protocol to the external server
                    mcpResult = await client.callTool(mcpTool.name, params)
                    return {
                        content: mcpResult.content,  // text, images, etc.
                        details: {}
                    }
            })
}
```

**What this means architecturally:**

```
LLM calls "mcp_github_search" with { query: "bug fix" }
    ↓
Agent loop dispatches to tool.execute()
    ↓
Extension wrapper fires tool_call event (extensions can block)
    ↓
MCP adapter's execute() forwards call over stdio/HTTP to MCP server
    ↓
MCP server runs the tool, returns result over MCP protocol
    ↓
MCP adapter converts result to AgentToolResult
    ↓
Extension wrapper fires tool_result event (extensions can modify)
    ↓
Result becomes a toolResult message in the conversation
    ↓
LLM sees the result on next turn
```

The LLM cannot tell the difference. A `callTool("mcp_github_search", ...)`
looks exactly like `callTool("Read", ...)` from the LLM's perspective.

---

## 18. Skills — Injected Documentation, Not Executable

Skills are fundamentally different from tools and MCP. They are **markdown
files** that get injected as user messages when invoked.

```
// Skill file: .pi/skills/review-pr/SKILL.md
---
name: review-pr
description: Reviews a PR for common issues
---

Read the PR diff and check for:
1. Security vulnerabilities (injection, XSS)
2. Missing error handling
3. Breaking API changes
Provide a summary with severity ratings.
```

**Invocation flow:**

```
User types: /skill:review-pr 42

AgentSession._expandSkillCommand("/skill:review-pr 42"):
    skillName = "review-pr"
    args = "42"
    skill = resourceLoader.getSkills().find(name == "review-pr")
    content = readFile(skill.filePath)
    body = stripFrontmatter(content)

    // Wrap in XML block with metadata
    return:
        <skill name="review-pr" location="/path/to/SKILL.md">
        References are relative to /path/to/skill-directory.

        Read the PR diff and check for:
        1. Security vulnerabilities (injection, XSS)
        2. Missing error handling
        3. Breaking API changes
        Provide a summary with severity ratings.
        </skill>

        42

// This entire string becomes the user message text.
// The LLM receives it as a regular user message and follows the instructions.
```

**How skills appear in the system prompt:**

```
// Only a lightweight catalog — NOT the full skill content
<available_skills>
  <skill>
    <name>review-pr</name>
    <description>Reviews a PR for common issues</description>
    <location>/path/to/.pi/skills/review-pr/SKILL.md</location>
  </skill>
</available_skills>

// The model can also load a skill by using the Read tool on the skill file.
// Skills with disable-model-invocation: true are hidden from this catalog.
```

---

## 19. Summary: How Each Mechanism Reaches the LLM

```
┌─────────────┬────────────────────┬────────────────────┬──────────────────────┐
│             │ Core Tools         │ Extension/MCP Tools│ Skills               │
├─────────────┼────────────────────┼────────────────────┼──────────────────────┤
│ What it is  │ Built-in function  │ Extension function │ Markdown file        │
│             │ (TypeScript)       │ (or MCP proxy)     │ (with frontmatter)   │
├─────────────┼────────────────────┼────────────────────┼──────────────────────┤
│ In system   │ YES                │ NO                 │ Name + description   │
│ prompt?     │ (full description) │                    │ only (catalog)       │
├─────────────┼────────────────────┼────────────────────┼──────────────────────┤
│ In tool     │ YES                │ YES                │ NO                   │
│ list?       │ (JSON Schema)      │ (JSON Schema)      │ (not a tool)         │
├─────────────┼────────────────────┼────────────────────┼──────────────────────┤
│ Who invokes │ LLM (tool call)    │ LLM (tool call)    │ User (/skill:name)   │
│             │                    │                    │ or LLM (Read file)   │
├─────────────┼────────────────────┼────────────────────┼──────────────────────┤
│ How LLM     │ toolResult message │ toolResult message │ User message         │
│ sees result │                    │                    │ (XML skill block)    │
├─────────────┼────────────────────┼────────────────────┼──────────────────────┤
│ Execution   │ In-process call    │ In-process call    │ N/A — text injection │
│             │                    │ (may proxy to MCP) │                      │
├─────────────┼────────────────────┼────────────────────┼──────────────────────┤
│ Extension   │ YES (wrapped)      │ YES (wrapped)      │ NO                   │
│ events?     │ tool_call/result   │ tool_call/result   │                      │
├─────────────┼────────────────────┼────────────────────┼──────────────────────┤
│ Can be      │ YES (via extension │ YES (tool_call     │ NO                   │
│ blocked?    │ tool_call handler) │ handler)           │                      │
└─────────────┴────────────────────┴────────────────────┴──────────────────────┘
```

**The key insight:** From the LLM's perspective, core tools and extension/MCP
tools are *indistinguishable* — they all appear as function definitions with
JSON Schema parameters. The difference is entirely in the host-side plumbing:
where the tool code lives, how it's discovered, and whether the call crosses
a process boundary (MCP) or stays in-process (core/extension).
