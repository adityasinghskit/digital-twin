import sys

from twin.agent.agent import Conversation

HELP = "Commands: /reset  /history  /help  /exit"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows console + emoji

    convo = Conversation()
    print("Digital twin ready. Type /help for commands.\n")

    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            break
        if user_input == "/help":
            print(HELP); continue
        if user_input == "/reset":
            convo.reset(); print("(conversation cleared)"); continue
        if user_input == "/history":
            for m in convo.messages:
                print(f"[{m.type}] {m.text}")
            continue

        print("twin> ", end="", flush=True)
        try:
            for text in convo.stream(user_input):
                print(text, end="", flush=True)
        except KeyboardInterrupt:
            print("\n(interrupted; turn not saved)"); continue
        except Exception as exc:
            print(f"\n(error: {exc})"); continue
        print("\n")


if __name__ == "__main__":
    main()