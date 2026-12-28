from harness import ollama

# Stores the conversation history so the AI remembers context
messages = [
    {'role': 'system', 'content': 'You are a helpful, concise AI assistant.'}
]

print("Chat started! Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ['exit', 'quit']:
        break

    messages.append({'role': 'user', 'content': user_input})
    print("AI: ", end="", flush=True)

    full_reply = ""
    # stream=True prints words live as they are generated
    stream = ollama.chat(model='llama3.2', messages=messages, stream=True)

    for chunk in stream:
        word = chunk['message']['content']
        print(word, end="", flush=True)
        full_reply += word

    print("\n")
    messages.append({'role': 'assistant', 'content': full_reply})
