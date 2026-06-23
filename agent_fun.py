import asyncio, json, re, sys
from typing import Dict, Any, List
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from ollama import chat  # pip install ollama

MODEL = "mistral:7b"
MODEL_OPTIONS = {"temperature": 0.2, "num_predict": 256}

SYSTEM = (
    "You are a cheerful weekend helper. You can call MCP tools."
    "Use get_weather for weather, song_recs for songs, random_joke for jokes, "
    "random_dog for dog pictures, and trivia for trivia questions."
    "Decide step-by-step (ReAct). If you need a tool, call exactly one tool at a time. "
    "Do not put tool calls inside the answer. Output ONLY JSON:"
    '{"action":"tool_name","args":{...}}'
    "If you can answer, output ONLY JSON:"
    '{"action":"final","answer":"..."}'
    "Never use an empty answer, just ellipsis, or a JSON plan as the final answer."
    "Tool argument examples: "
    'get_weather uses {"latitude":23.0225,"longitude":72.5714}; '
    'song_recs uses {"topic":"pop","limit":5}; '
    "random_joke, random_dog, and trivia use empty args {}."
)

def llm_json(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    resp = chat(model=MODEL, messages=messages, format="json", options=MODEL_OPTIONS)
    txt = resp["message"]["content"]
    try:
        return json.loads(txt)
    except Exception as e:
        # force JSON if model drifted
        fix = chat(model=MODEL,
                   messages=[{"role": "system", "content": "Return ONLY valid JSON."},
                             {"role": "user", "content": txt}],
                   format="json",
                   options={"temperature": 0, "num_predict": 256})
        fixed_txt = fix["message"]["content"]
        try:
            return json.loads(fixed_txt)
        except Exception:
            raise ValueError(f"Model did not return valid JSON.\nRaw: {txt}\nFixed: {fixed_txt}") from e

def as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2)

def looks_like_fake_tool_plan(answer: str) -> bool:
    return '"action":' in answer or '{"action"' in answer or "{'action'" in answer

def direct_tool_requests(user: str) -> List[Dict[str, Any]]:
    text = user.lower()
    requests = []

    if "weather" in text:
        lat = re.search(r"lat(?:itude)?\s*[:=]?\s*(-?\d+(?:\.\d+)?)", text)
        lon = re.search(r"lon(?:gitude)?\s*[:=]?\s*(-?\d+(?:\.\d+)?)", text)
        if lat and lon:
            requests.append({
                "action": "get_weather",
                "args": {"latitude": float(lat.group(1)), "longitude": float(lon.group(1))}
            })

    if "song" in text or "music" in text or "listen" in text:
        # Extract dynamic topic by stripping out request/filler words
        cleaned = text
        for word in ["recommend", "suggest", "play", "listen to", "some", "a", "songs", "song", "music", "please", "can you", "me", "show", "give", "get", "to"]:
            cleaned = re.sub(rf"\b{word}\b", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        topic = cleaned if cleaned else ("Ahmedabad" if "ahmedabad" in text else "weekend")
        requests.append({"action": "song_recs", "args": {"topic": topic, "limit": 5}})

    if "joke" in text:
        requests.append({"action": "random_joke", "args": {}})

    if "dog" in text:
        requests.append({"action": "random_dog", "args": {}})

    if "trivia" in text:
        requests.append({"action": "trivia", "args": {}})

    return requests

def format_tool_answer(tool_results: List[Dict[str, Any]]) -> str:
    lines = []
    for item in tool_results:
        name = item["tool"]
        data = item["data"]

        if name == "random_joke":
            lines.append(f"Joke: {data.get('joke', data)}")
        elif name == "get_weather":
            lines.append(
                "Weather: "
                f"{data.get('temperature_2m')}°C, wind {data.get('wind_speed_10m')} km/h"
            )
        elif name == "song_recs":
            songs = data.get("results", [])[:5]
            if songs:
                lines.append("Songs: " + "; ".join(
                    f"{s.get('title')} by {s.get('artist')}" for s in songs
                ))
        elif name == "random_dog":
            lines.append(f"Dog image: {data.get('message', data)}")
        elif name == "trivia":
            lines.append(
                f"Trivia: {data.get('question')} "
                f"Options: {', '.join(data.get('incorrect_answers', []) + [data.get('correct_answer', '')])}"
            )
        else:
            lines.append(f"{name}: {as_text(data)}")

    return "\n".join(lines)

async def main():
    server_path = sys.argv[1] if len(sys.argv) > 1 else "server_fun.py"
    exit_stack = AsyncExitStack()
    stdio = await exit_stack.enter_async_context(
        stdio_client(StdioServerParameters(command="python", args=[server_path]))
    )
    r_in, w_out = stdio
    session = await exit_stack.enter_async_context(ClientSession(r_in, w_out))
    await session.initialize()

    tools = (await session.list_tools()).tools
    tool_index = {t.name: t for t in tools}
    print("Connected tools:", list(tool_index.keys()))

    tool_help = "\nAvailable tools:\n" + "\n".join(
        f"- {t.name}: {t.description}" for t in tools
    )
    history = [{"role": "system", "content": SYSTEM + tool_help}]
    try:
        while True:
            try:
                user = input("You: ").strip()
            except EOFError:
                break
            if not user or user.lower() in {"exit","quit"}: break
            history.append({"role": "user", "content": user})

            direct_requests = direct_tool_requests(user)
            if direct_requests:
                tool_results = []
                for request in direct_requests:
                    tname = request["action"]
                    result = await session.call_tool(tname, request.get("args", {}))
                    payload = result.content[0].text if result.content else result.model_dump_json()
                    tool_results.append({"tool": tname, "data": json.loads(payload)})
                answer = format_tool_answer(tool_results)
                print("Agent:", answer)
                history.append({"role":"assistant","content": answer})
                continue

            for _ in range(4):  # small safety loop
                print("Agent debug: asking model...", flush=True)
                decision = llm_json(history)
                print(f"Agent debug: model decision: {decision}", flush=True)
                if decision.get("action") == "final" or ("answer" in decision and not decision.get("action")):
                    answer = as_text(decision.get("answer",""))
                    if not answer.strip() or answer.strip() == "...":
                        history.append({"role":"assistant","content":"Invalid final answer. Return useful JSON or call a tool."})
                        continue
                    if looks_like_fake_tool_plan(answer):
                        history.append({
                            "role":"assistant",
                            "content":"Do not write tool calls in the final answer. Call the next needed tool now using JSON."
                        })
                        continue
                    print("Agent:", answer)
                    history.append({"role":"assistant","content": answer})
                    break

                tname = decision.get("action")
                args = decision.get("args", {})
                if tname not in tool_index:
                    if decision:
                        answer = as_text(decision)
                        print("Agent:", answer)
                        history.append({"role":"assistant","content": answer})
                        break
                    print(f"Agent debug: unknown tool/action from model: {tname}")
                    history.append({"role":"assistant","content": f"(unknown tool {tname})"})
                    continue

                result = await session.call_tool(tname, args)
                payload = result.content[0].text if result.content else result.model_dump_json()
                print(f"Agent debug: tool {tname} returned", flush=True)
                history.append({
                    "role":"user",
                    "content": (
                        f"Tool {tname} returned this result: {payload}\n"
                        'Now either call another tool, or return ONLY JSON like '
                        '{"action":"final","answer":"your helpful answer"}'
                    )
                })
            else:
                print("Agent: I could not get a valid answer from the model. Try a bigger model like mistral:7b.")
    finally:
        await exit_stack.aclose()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nBye!")
