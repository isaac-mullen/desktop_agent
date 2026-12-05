import ollama
from  pathlib import Path

ALLOWED_DIR = Path("./temp").resolve()

def main() -> None:

    messages=[{"role": "user", "content": "write the capital of the US in a .txt file"}]

    response = ollama.chat(
        model="qwen3.5:4b",
        messages=messages,
        tools=[write_to_file]
    )

    # adding the model response to the message history for context
    messages.append(response.message)
    
    # if there are no tool calls required, just respond normally
    if not response.message.tool_calls:
        print(response.message.content)
        return

    call = response.message.tool_calls[0]
    result = write_to_file(**call.function.arguments) # ** unpacks dictionary into key value pairs for function call

    messages.append({"role": "tool", "tool_name": call.function.name, "content": str(result)})

    final_response = ollama.chat(
        model="qwen3.5:4b",
        messages=messages,
        tools=[write_to_file]
        )
    print(final_response.message.content)

def write_to_file(file_name: str, content: str) -> str:
    if Path(file_name).is_absolute():
        return "Error: Absolute paths are not allowed"
    
    dest = (ALLOWED_DIR / file_name).resolve()

    if not dest.is_relative_to(ALLOWED_DIR):
        return "Error: Path is outside allowed directory."

    ALLOWED_DIR.mkdir(parents=True, exist_ok=True)

    try:
        dest.write_text(content)
    except OSError as e:
        return f"Failed to write file: {e}"
        
    return f"Successfully created {file_name}"

if __name__ == "__main__":
    main()