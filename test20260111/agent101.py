import instructor
import os
import logging
from dotenv import load_dotenv
from typing import Union, Literal, TypedDict
from pydantic import BaseModel, Field

load_dotenv()

from openai import OpenAI
from langfuse import observe, propagate_attributes
from langgraph.graph import StateGraph, END

# 配置日志
logging.basicConfig()
logging.getLogger("openai").setLevel(logging.DEBUG)
logging.getLogger("httpx").setLevel(logging.WARNING)

LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST")

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL")
# print(f'OPENAI_BASE_URL: {OPENAI_BASE_URL}')
# print(f'OPENAI_API_KEY: {OPENAI_API_KEY}')
# print(f'OPENAI_MODEL: {OPENAI_MODEL}')


class GetWeather(BaseModel):
    """获取指定城市的天气"""
    tool_name: Literal["weather"] = "weather"
    city: str = Field(..., description="城市名称，如：北京")


class GetLocation(BaseModel):
    """获取用户的地理位置"""
    tool_name: Literal["location"] = "location"
    reason: str = Field(..., description="需要定位的原因")


class ToolSelection(BaseModel):
    decision: Union[GetWeather, GetLocation]


# --- 第二步：初始化客户端 ---
# 注意顺序：先初始化 Langfuse 的 OpenAI，再交给 Instructor
raw_client = OpenAI(
    base_url=OPENAI_BASE_URL,
    api_key=OPENAI_API_KEY,
)

# 使用 Instructor 包装。mode=JSON 在 Qwen/DeepSeek 上通常比 TOOLS 更稳定
client = instructor.from_openai(raw_client, mode=instructor.Mode.JSON)


# --- 第三步：定义 LangGraph 状态与节点 ---

class GraphState(TypedDict):
    user_input: str
    selection: Union[GetWeather, GetLocation, None]
    final_result: str
    session_id: str  # 建议放入 state 中管理


# 节点1：意图识别与参数提取
@observe(name="Intent_Analysis")
def intent_analyzer(state: GraphState):
    print("--- 正在分析用户意图 ---")

    with propagate_attributes(session_id=state["session_id"]):

        # 2. 这里的 create() 就不再需要传 langfuse_ 参数了，保持干净
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            response_model=ToolSelection,
            messages=[{"role": "user", "content": state["user_input"]}]
        )

    return {"selection": resp.decision}


@observe()
def handle_weather(state: GraphState):
    city = state["selection"].city
    print(f"--- 执行天气 API: 查询 {city} ---")
    return {"final_result": f"{city}今天晴转多云，20度。"}


@observe()
def handle_location(state: GraphState):
    print("--- 执行定位 API ---")
    return {"final_result": "定位成功：您当前在上海市浦东新区。"}


# --- 第四步：构建路由逻辑 ---

def router(state: GraphState):
    if state["selection"].tool_name == "weather":
        return "go_weather"
    return "go_location"


# --- 第五步：组装图 ---

workflow = StateGraph(GraphState)

workflow.add_node("analyzer", intent_analyzer)
workflow.add_node("weather_worker", handle_weather)
workflow.add_node("location_worker", handle_location)

workflow.set_entry_point("analyzer")

workflow.add_conditional_edges(
    "analyzer",
    router,
    {
        "go_weather": "weather_worker",
        "go_location": "location_worker"
    }
)

workflow.add_edge("weather_worker", END)
workflow.add_edge("location_worker", END)

app = workflow.compile()

from draw_mermaid_util import draw_mermaid
draw_mermaid(app, __file__)


# --- 运行测试 ---

# 包装运行过程以获得完整的 Trace
@observe(name="Main_Workflow")
def run_test(text, s_id):
    return app.invoke({"user_input": text, "session_id": s_id})


if __name__ == "__main__":
    print("测试1：")
    res1 = run_test("北京今天冷不冷？", "session_003")
    print(f"最终结果: {res1['final_result']}\n")

    print("测试2：")
    res2 = run_test("告诉我在哪，我要打车", "session_004")
    print(f"最终结果: {res2['final_result']}")