from src.agent.agent_sql import agent


def main():
    question = input("请输入你的问题: ").strip()
    if not question:
        print("问题不能为空。")
        return

    result = agent.invoke({"messages": [("user", question)]})
    print("\n回答：")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
