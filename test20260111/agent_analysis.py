# data_analysis_agent.py
import os
import asyncio
import json
from typing import List, Dict, Any, Optional, Annotated, TypedDict
from datetime import datetime, timedelta
from enum import Enum
from dotenv import load_dotenv
import pandas as pd
import numpy as np
from pydantic import BaseModel, Field
import instructor
from openai import OpenAI
from langfuse import Langfuse
from langgraph.graph import StateGraph, END
from langgraph.checkpoint import MemorySaver
import uuid
import nest_asyncio

nest_asyncio.apply()

# 加载环境变量
load_dotenv()

# 初始化客户端
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
langfuse_client = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
)

# 配置instructor用于结构化输出
client = instructor.patch(openai_client, mode=instructor.Mode.MD_JSON)


# ==================== 数据模型 ====================
class QueryIntent(BaseModel):
    """查询意图分析"""
    intent_type: str = Field(description="意图类型: query_data, analysis, visualization, trend")
    confidence: float = Field(description="置信度", ge=0, le=1)
    entities: List[str] = Field(description="识别的实体列表")
    time_period: Optional[str] = Field(description="时间周期，如: last_week, last_month")
    metrics: List[str] = Field(description="关注的指标，如: sales, revenue, users")


class SQLQuery(BaseModel):
    """生成的SQL查询"""
    query: str = Field(description="SQL查询语句")
    description: str = Field(description="查询描述")
    parameters: Dict[str, Any] = Field(description="查询参数")


class AnalysisResult(BaseModel):
    """分析结果"""
    summary: str = Field(description="分析总结")
    insights: List[str] = Field(description="关键洞察")
    recommendations: List[str] = Field(description="建议")
    visualization_type: Optional[str] = Field(description="可视化类型")


# ==================== LangGraph状态定义 ====================
class AgentState(TypedDict):
    """LangGraph状态定义"""
    session_id: str
    user_id: str
    message: str
    conversation_history: List[Dict[str, str]]
    intent: Optional[QueryIntent]
    sql_query: Optional[SQLQuery]
    query_result: Optional[pd.DataFrame]
    analysis: Optional[AnalysisResult]
    response: Optional[str]
    tool_calls: List[str]
    current_step: str
    error: Optional[str]


# ==================== 数据分析工具 ====================
class DataAnalysisTools:
    """数据分析工具集"""

    def __init__(self, session_id: str, user_id: str):
        self.session_id = session_id
        self.user_id = user_id
        self.sales_data = self._generate_mock_sales_data()
        self.user_data = self._generate_mock_user_data()

    def _generate_mock_sales_data(self) -> pd.DataFrame:
        """生成模拟销售数据"""
        np.random.seed(42)
        dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='D')
        products = ['Product_A', 'Product_B', 'Product_C', 'Product_D']
        regions = ['North', 'South', 'East', 'West']

        data = []
        for _ in range(1000):
            data.append({
                'date': np.random.choice(dates),
                'product': np.random.choice(products),
                'region': np.random.choice(regions),
                'sales_amount': np.random.normal(1000, 200),
                'quantity': np.random.randint(1, 20),
                'customer_id': f"CUST{np.random.randint(1000, 9999)}"
            })
        return pd.DataFrame(data)

    def _generate_mock_user_data(self) -> pd.DataFrame:
        """生成模拟用户数据"""
        np.random.seed(42)
        return pd.DataFrame({
            'user_id': [f'U{str(i).zfill(4)}' for i in range(1, 101)],
            'signup_date': pd.date_range(start='2024-01-01', periods=100, freq='D'),
            'country': np.random.choice(['US', 'UK', 'CA', 'AU'], 100),
            'plan': np.random.choice(['Free', 'Basic', 'Pro', 'Enterprise'], 100, p=[0.3, 0.4, 0.2, 0.1]),
            'revenue': np.random.normal(100, 30, 100).clip(0)
        })

    def execute_sql_query(self, query: str, trace: Any = None) -> pd.DataFrame:
        """执行SQL查询"""
        span = None
        if trace:
            span = trace.span(
                name="sql_execution",
                input={"query": query},
                metadata={
                    "tool": "execute_sql_query",
                    "database": "mock_sales_db"
                }
            )

        try:
            # 解析模拟的SQL查询
            query_lower = query.lower()

            if "sales" in query_lower and "product" in query_lower:
                result = self.sales_data.groupby('product').agg({
                    'sales_amount': 'sum',
                    'quantity': 'sum'
                }).reset_index()

            elif "sales" in query_lower and "region" in query_lower:
                result = self.sales_data.groupby('region').agg({
                    'sales_amount': 'sum',
                    'quantity': 'count'
                }).reset_index()

            elif "daily" in query_lower and "sales" in query_lower:
                result = self.sales_data.set_index('date').resample('D')['sales_amount'].sum().reset_index()

            elif "users" in query_lower and "plan" in query_lower:
                result = self.user_data.groupby('plan').agg({
                    'user_id': 'count',
                    'revenue': 'sum'
                }).reset_index().rename(columns={'user_id': 'user_count'})

            else:
                # 默认返回部分数据
                result = self.sales_data.head(20)

            if span:
                span.end(
                    output={
                        "row_count": len(result),
                        "column_count": len(result.columns)
                    },
                    metadata={
                        "data_shape": f"{len(result)}x{len(result.columns)}"
                    }
                )

            return result

        except Exception as e:
            if span:
                span.end(status_message=str(e))
            raise

    def perform_statistical_analysis(self, data: pd.DataFrame, trace: Any = None) -> Dict[str, Any]:
        """执行统计分析"""
        span = None
        if trace:
            span = trace.span(
                name="statistical_analysis",
                input={"data_shape": data.shape},
                metadata={"tool": "statistical_analysis"}
            )

        try:
            # 基本统计分析
            analysis = {
                "summary_stats": {
                    "mean": float(data.select_dtypes(include=[np.number]).mean().mean()),
                    "std": float(data.select_dtypes(include=[np.number]).std().mean()),
                    "min": float(data.select_dtypes(include=[np.number]).min().min()),
                    "max": float(data.select_dtypes(include=[np.number]).max().max())
                },
                "data_info": {
                    "rows": len(data),
                    "columns": len(data.columns),
                    "memory_usage": f"{data.memory_usage(deep=True).sum() / 1024:.2f} KB"
                },
                "missing_values": int(data.isnull().sum().sum())
            }

            if span:
                span.end(
                    output={"analysis_type": "descriptive_stats"},
                    metadata={"computation_time": "0.5s"}
                )

            return analysis

        except Exception as e:
            if span:
                span.end(status_message=str(e))
            raise

    def generate_visualization_suggestion(self, data: pd.DataFrame, question: str, trace: Any = None) -> Dict[str, Any]:
        """生成可视化建议"""
        span = None
        if trace:
            span = trace.span(
                name="visualization_suggestion",
                input={"question": question, "data_shape": data.shape},
                metadata={"tool": "generate_visualization_suggestion"}
            )

        try:
            suggestion = {
                "chart_type": "line_chart",
                "x_axis": "date" if 'date' in data.columns else data.columns[0],
                "y_axis": [col for col in data.columns if col != 'date'][
                    :2] if 'date' in data.columns else data.columns[1:3],
                "reasoning": "Line chart适合展示时间趋势"
            }

            if len(data) < 10:
                suggestion["chart_type"] = "bar_chart"
                suggestion["reasoning"] = "数据点较少，使用柱状图更合适"
            elif "comparison" in question.lower():
                suggestion["chart_type"] = "bar_chart"
                suggestion["reasoning"] = "比较不同类别，使用柱状图"

            if span:
                span.end(
                    output={"suggestion": suggestion["chart_type"]},
                    metadata={"chart_reasoning": suggestion["reasoning"]}
                )

            return suggestion

        except Exception as e:
            if span:
                span.end(status_message=str(e))
            raise


# ==================== LangGraph节点定义 ====================
class DataAnalysisAgent:
    """数据分析Agent"""

    def __init__(self):
        self.memory = MemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self):
        """构建LangGraph"""
        workflow = StateGraph(AgentState)

        # 添加节点
        workflow.add_node("intent_analysis", self.intent_analysis_node)
        workflow.add_node("query_generation", self.query_generation_node)
        workflow.add_node("data_retrieval", self.data_retrieval_node)
        workflow.add_node("data_analysis", self.data_analysis_node)
        workflow.add_node("response_generation", self.response_generation_node)
        workflow.add_node("error_handling", self.error_handling_node)

        # 设置入口点
        workflow.set_entry_point("intent_analysis")

        # 添加边
        workflow.add_edge("intent_analysis", "query_generation")
        workflow.add_edge("query_generation", "data_retrieval")
        workflow.add_edge("data_retrieval", "data_analysis")
        workflow.add_edge("data_analysis", "response_generation")
        workflow.add_edge("response_generation", END)

        # 错误处理边
        workflow.add_edge("intent_analysis", "error_handling", "error")
        workflow.add_edge("query_generation", "error_handling", "error")
        workflow.add_edge("data_retrieval", "error_handling", "error")
        workflow.add_edge("data_analysis", "error_handling", "error")
        workflow.add_edge("error_handling", END)

        return workflow.compile(checkpointer=self.memory)

    def intent_analysis_node(self, state: AgentState) -> AgentState:
        """意图分析节点"""
        # 为每个节点创建span
        session = langfuse_client.session(
            session_id=state["session_id"],
            user_id=state["user_id"]
        )

        trace = session.trace(
            name="intent_analysis",
            input={"question": state["message"]},
            metadata={
                "conversation_length": len(state["conversation_history"])
            }
        )

        with trace.span(name="llm_intent_analysis") as span:
            # 使用instructor进行结构化意图分析
            intent = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": """你是一个数据分析专家。分析用户的问题意图，并返回结构化信息。
                    意图类型包括: query_data, analysis, visualization, trend, comparison, forecast"""},
                    {"role": "user", "content": f"分析这个问题: {state['message']}"}
                ],
                response_model=QueryIntent
            )

            span.end(
                output={
                    "intent_type": intent.intent_type,
                    "confidence": intent.confidence
                },
                metadata={
                    "model": "gpt-3.5-turbo",
                    "entities": intent.entities
                }
            )

        trace.end()

        return {
            **state,
            "intent": intent,
            "current_step": "intent_analysis_complete"
        }

    def query_generation_node(self, state: AgentState) -> AgentState:
        """SQL查询生成节点"""
        session = langfuse_client.session(
            session_id=state["session_id"],
            user_id=state["user_id"]
        )

        trace = session.trace(
            name="sql_generation",
            input={
                "question": state["message"],
                "intent": state["intent"].dict() if state["intent"] else None
            }
        )

        with trace.span(name="llm_sql_generation") as span:
            # 生成SQL查询
            sql_query = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": """你是一个SQL专家。根据用户问题生成SQL查询。
                    数据库表: 
                    - sales_data(date, product, region, sales_amount, quantity, customer_id)
                    - user_data(user_id, signup_date, country, plan, revenue)"""},
                    {"role": "user", "content": f"为这个问题生成SQL: {state['message']}"}
                ],
                response_model=SQLQuery
            )

            span.end(
                output={"query": sql_query.query},
                metadata={
                    "model": "gpt-3.5-turbo",
                    "table_referenced": "sales_data" if "sales" in sql_query.query.lower() else "user_data"
                }
            )

        trace.end()

        return {
            **state,
            "sql_query": sql_query,
            "current_step": "query_generated",
            "tool_calls": state.get("tool_calls", []) + ["sql_generation"]
        }

    def data_retrieval_node(self, state: AgentState) -> AgentState:
        """数据检索节点"""
        session = langfuse_client.session(
            session_id=state["session_id"],
            user_id=state["user_id"]
        )

        trace = session.trace(
            name="data_retrieval",
            input={
                "sql_query": state["sql_query"].query if state["sql_query"] else None
            }
        )

        # 初始化工具
        tools = DataAnalysisTools(state["session_id"], state["user_id"])

        with trace.span(name="execute_query") as span:
            try:
                # 执行查询
                query_result = tools.execute_sql_query(
                    state["sql_query"].query if state["sql_query"] else "",
                    trace
                )

                span.end(
                    output={"row_count": len(query_result)},
                    metadata={"data_shape": f"{len(query_result)}x{len(query_result.columns)}"}
                )

            except Exception as e:
                span.end(status_message=str(e))
                raise

        trace.end()

        return {
            **state,
            "query_result": query_result,
            "current_step": "data_retrieved",
            "tool_calls": state.get("tool_calls", []) + ["data_retrieval"]
        }

    def data_analysis_node(self, state: AgentState) -> AgentState:
        """数据分析节点"""
        session = langfuse_client.session(
            session_id=state["session_id"],
            user_id=state["user_id"]
        )

        trace = session.trace(
            name="data_analysis",
            input={
                "data_shape": state["query_result"].shape if state["query_result"] is not None else None,
                "intent": state["intent"].dict() if state["intent"] else None
            }
        )

        tools = DataAnalysisTools(state["session_id"], state["user_id"])

        with trace.span(name="perform_analysis") as span:
            try:
                # 统计分析
                stats = tools.perform_statistical_analysis(state["query_result"], trace)

                # 可视化建议
                viz_suggestion = tools.generate_visualization_suggestion(
                    state["query_result"],
                    state["message"],
                    trace
                )

                # 使用LLM生成分析结果
                analysis_response = client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": """你是数据分析师。基于数据和问题生成分析结果。"""},
                        {"role": "user", "content": f"""
                        问题: {state['message']}
                        数据摘要: {state['query_result'].head().to_string() if state['query_result'] is not None else '无数据'}
                        统计结果: {json.dumps(stats, indent=2)}
                        可视化建议: {json.dumps(viz_suggestion, indent=2)}

                        请提供分析总结、洞察和建议。
                        """}
                    ],
                    response_model=AnalysisResult
                )

                span.end(
                    output={"analysis_type": "statistical"},
                    metadata={
                        "data_points": len(state["query_result"]) if state["query_result"] is not None else 0,
                        "viz_suggestion": viz_suggestion.get("chart_type")
                    }
                )

            except Exception as e:
                span.end(status_message=str(e))
                raise

        trace.end()

        return {
            **state,
            "analysis": analysis_response,
            "current_step": "analysis_complete",
            "tool_calls": state.get("tool_calls", []) + ["data_analysis"]
        }

    def response_generation_node(self, state: AgentState) -> AgentState:
        """响应生成节点"""
        session = langfuse_client.session(
            session_id=state["session_id"],
            user_id=state["user_id"]
        )

        trace = session.trace(
            name="response_generation",
            input={
                "analysis": state["analysis"].dict() if state["analysis"] else None,
                "data_shape": state["query_result"].shape if state["query_result"] is not None else None
            }
        )

        with trace.span(name="llm_response_generation") as span:
            # 生成最终响应
            response = client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": """你是数据分析助手。基于分析结果生成友好、有帮助的回答。
                    包含: 1) 简要总结 2) 关键发现 3) 建议 4) 可视化建议（如果适用）"""},
                    {"role": "user", "content": f"""
                    原始问题: {state['message']}

                    分析结果:
                    {json.dumps(state['analysis'].dict(), indent=2) if state['analysis'] else '无分析结果'}

                    数据概览:
                    {state['query_result'].head().to_string() if state['query_result'] is not None else '无数据'}

                    请生成回答。
                    """}
                ]
            )

            final_response = response.choices[0].message.content

            span.end(
                output={"response_length": len(final_response)},
                metadata={"model": "gpt-4"}
            )

        trace.end()

        return {
            **state,
            "response": final_response,
            "current_step": "response_generated",
            "tool_calls": state.get("tool_calls", []) + ["response_generation"]
        }

    def error_handling_node(self, state: AgentState) -> AgentState:
        """错误处理节点"""
        session = langfuse_client.session(
            session_id=state["session_id"],
            user_id=state["user_id"]
        )

        trace = session.trace(
            name="error_handling",
            input={"error_state": state.get("error", "unknown")},
            metadata={"current_step": state.get("current_step", "unknown")}
        )

        with trace.span(name="generate_error_response") as span:
            error_response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": """你是技术支持助手。为用户提供友好的错误解释和建议。"""},
                    {"role": "user", "content": f"""
                    用户的问题: {state.get('message', '未知问题')}

                    在处理过程中遇到了问题。请为用户生成一个有帮助的错误响应，并提供可能的解决方案。
                    """}
                ]
            )

            span.end(
                output={"error_handled": True},
                metadata={"response_type": "error"}
            )

        trace.end()

        return {
            **state,
            "response": error_response.choices[0].message.content,
            "current_step": "error_handled"
        }

    async def process_message(self, user_id: str, session_id: str, message: str) -> str:
        """处理用户消息"""
        # 初始化状态
        initial_state: AgentState = {
            "session_id": session_id,
            "user_id": user_id,
            "message": message,
            "conversation_history": [],
            "intent": None,
            "sql_query": None,
            "query_result": None,
            "analysis": None,
            "response": None,
            "tool_calls": [],
            "current_step": "start",
            "error": None
        }

        try:
            # 执行图
            config = {"configurable": {"thread_id": session_id}}
            result = await self.graph.ainvoke(initial_state, config)

            return result["response"]

        except Exception as e:
            # 记录错误
            langfuse_client.trace(
                name="agent_error",
                session_id=session_id,
                user_id=user_id,
                input={"message": message},
                metadata={"error": str(e)},
                level="ERROR"
            )
            return f"抱歉，处理您的请求时出现了错误: {str(e)}"


# ==================== 会话管理器 ====================
class SessionManager:
    """用户会话管理器"""

    def __init__(self):
        self.agent = DataAnalysisAgent()
        self.sessions = {}  # 存储活跃会话

    def create_session(self, user_id: str) -> str:
        """创建新会话"""
        session_id = f"session_{user_id}_{int(datetime.now().timestamp())}"
        self.sessions[session_id] = {
            "user_id": user_id,
            "created_at": datetime.now(),
            "message_count": 0,
            "last_activity": datetime.now()
        }

        # 在Langfuse中记录会话开始
        langfuse_client.session(
            session_id=session_id,
            user_id=user_id,
            metadata={
                "created_at": datetime.now().isoformat(),
                "session_type": "data_analysis"
            }
        )

        return session_id

    async def process_message(self, user_id: str, session_id: str, message: str) -> str:
        """处理用户消息"""
        if session_id not in self.sessions:
            session_id = self.create_session(user_id)

        # 更新会话活动
        self.sessions[session_id]["last_activity"] = datetime.now()
        self.sessions[session_id]["message_count"] += 1

        # 处理消息
        response = await self.agent.process_message(user_id, session_id, message)

        return response, session_id

    def get_session_info(self, session_id: str) -> Dict:
        """获取会话信息"""
        return self.sessions.get(session_id, {})


# ==================== 主程序 ====================
async def main():
    """主程序"""
    print("=" * 60)
    print("数据分析对话Agent演示")
    print("=" * 60)
    print("版本: OpenAI 2.15.0, Langfuse 3.11.2, Instructor 1.14.2")
    print()

    # 初始化会话管理器
    session_manager = SessionManager()

    # 模拟用户
    user_id = "user_123"

    # 示例对话
    questions = [
        "帮我分析一下上个月的销售数据",
        "不同产品的销售额对比如何？",
        "用户按订阅计划分组的统计情况"
    ]

    session_id = None

    for i, question in enumerate(questions, 1):
        print(f"\n[用户 {i}/{len(questions)}] {question}")
        print("-" * 40)

        response, session_id = await session_manager.process_message(user_id, session_id, question)

        print(f"[Agent] {response}")
        print()

        # 获取会话信息
        session_info = session_manager.get_session_info(session_id)
        print(f"会话状态: {session_info.get('message_count', 0)} 条消息")
        print()


if __name__ == "__main__":
    asyncio.run(main())