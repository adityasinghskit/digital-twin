import argparse
import sys

from twin.config import settings

HELP = "Commands: /reset  /history  /sources  /help  /exit"


def chat() -> None:
    from twin.agent.agent import Conversation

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
        if user_input == "/sources":
            if not convo.last_hits:
                print("(no notes used last turn)")
            for h in convo.last_hits:
                print(f"  {h.score:.3f}  {h.source}")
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
    sub = parser.add_subparsers(dest="cmd")

    p_ingest = sub.add_parser("ingest", help="embed notes into the knowledge base")
    p_ingest.add_argument("path", nargs="?", default=settings.knowledge_dir)

    p_search = sub.add_parser("search", help="debug retrieval: show nearest chunks")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=5)

    args = parser.parse_args()

    if args.cmd == "ingest":
        from twin.knowledge.ingest import ingest_path
        ingest_path(args.path)
    elif args.cmd == "search":
        from twin.knowledge.retriever import search
        hits = search(args.query, k=args.k, min_score=-1)  # -1: show everything
        if not hits:
            print("(knowledge base is empty; run `twin ingest` first)")
        for h in hits:
            print(f"{h.score:.3f}  {h.source}\n    {h.content[:150]!r}\n")
    else:
        chat()


if __name__ == "__main__":
    main()
