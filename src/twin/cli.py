import argparse
import sys
from pathlib import Path

from twin.config import settings

HELP = "Commands: /new  /history  /summary  /facts  /search <text>  /help  /exit"


def chat(session_id: int | None) -> None:
    from twin.agent.agent import Conversation
    from twin.memory import facts, history, semantic

    user_id = history.get_or_create_user(settings.user_name)
    if session_id is None:
        session_id = history.create_session(user_id)
        print(f"Started session {session_id}.")
    else:
        existing = history.get_session(session_id)
        if existing is None or existing.user_id != user_id:
            print(f"No session {session_id}. Run `twin sessions` to list yours.")
            return
        print(f"Resuming session {session_id}.")

    convo = Conversation(session_id, user_id)
    print(f"Resume later with: twin --session {session_id}   (/help for commands)\n")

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
        if user_input == "/new":
            convo.session_id = history.create_session(user_id)
            print(f"(started session {convo.session_id})"); continue
        if user_input == "/facts":
            print(facts.format_facts(facts.list_facts(user_id))); continue
        if user_input.startswith("/search "):
            query = user_input.removeprefix("/search ")
            print(semantic.format_memories(semantic.retrieve(user_id, query))); continue
        if user_input in ("/history", "/summary"):
            summary, msgs = history.load_window(convo.session_id)
            print(f"[summary] {summary or '(none yet)'}")
            if user_input == "/history":
                for m in msgs:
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


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows console + emoji

    parser = argparse.ArgumentParser(prog="twin", description="Your digital twin.")
    parser.add_argument("--session", type=int, help="resume a session by id")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("sessions", help="list your sessions")
    ingest = sub.add_parser("ingest", help="add documents to memory")
    ingest.add_argument("path", type=Path, help="a file or folder (.md, .txt, .pdf)")

    args = parser.parse_args()

    if args.cmd == "sessions":
        from twin.memory import history
        user_id = history.get_or_create_user(settings.user_name)
        rows = history.list_sessions(user_id)
        if not rows:
            print("(no sessions yet; run `twin` to start one)")
        for s in rows:
            preview = (s.preview or "")[:60]
            print(f"{s.id:>4}  {s.updated_at:%Y-%m-%d %H:%M}  {s.n:>3} msgs  {preview!r}")
    elif args.cmd == "ingest":
        from twin.memory import history
        from twin.memory.ingest import ingest_path
        ingest_path(history.get_or_create_user(settings.user_name), args.path)
    else:
        chat(args.session)


if __name__ == "__main__":
    main()
