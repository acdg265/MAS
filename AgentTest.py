import os
import asyncio
import dotenv
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, function_tool,RunConfig

dotenv.load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")
gemini_base_url = os.getenv("GEMINI_BASE_URL")
config_without_tracing = RunConfig(tracing_disabled=True)
gemini_client = AsyncOpenAI(base_url=gemini_base_url, api_key=gemini_api_key)
message_list=[]
@function_tool
def get_weather(city: str) -> str:
    return f"The weather in {city} is sunny."


@function_tool
def read_file(file_path: str) -> str:
    try:
        with open(file_path, "r") as file:
            return file.read()  
    except Exception as e:
        print(f"Error reading file: {e}")
        return str(e)

gemini_agent = Agent(
    name="Gemini Assistant",
    instructions="你是由 Google 开发的、名为 Gemini 的乐于助人的 AI 助手。",
    model=OpenAIChatCompletionsModel(
        model="gemini-2.5-flash",
        openai_client=gemini_client,
    ),
    tools=[get_weather, read_file]
)

async def main():

    runner = Runner()
    print("--- 与 Gemini 智能体交互 ---")
    print("您可以开始聊天了 (输入 'exit' 或 'quit' 结束对话)")
    
    while True:
        try:
     
            user_input = input("You: ")

      
            if user_input.lower() in ["exit", "quit"]:
                print("Gemini Agent: 感谢使用，再见！")
                break

            message_list.append({"role": "user", "content": user_input})
            result = await runner.run(
                starting_agent=gemini_agent,
                input=message_list,
                run_config=config_without_tracing
            )
            
            message_list.append({"role": "assistant", "content": result.final_output})
            print(f"Gemini Agent: {result.final_output}\n")

        except KeyboardInterrupt:
            print("\nGemini Agent: 感谢使用，再见！")
            break
        except Exception as e:
            print(f"发生错误: {e}")
            break

if __name__ == "__main__":
    asyncio.run(main())
