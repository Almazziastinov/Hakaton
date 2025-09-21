from typing import List, Dict, Any, Optional, TypedDict
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from pydantic import BaseModel
import os
import json

# Импортируем готовых агентов
from Course_wf import courses_agent_graph, AgentState as CoursesAgentState
from Vacancy_wf import internal_jobs_agent_graph, AgentState as JobsAgentState


os.environ["SCIBOX_API_KEY"] = "sk-qni-rrXVfauvuZJU-ibZnA"

class EmployeeData(BaseModel):
    id: str
    name: str
    position: str
    skills: List[str]
    department: str
    experience_years: int
    current_project: Optional[str] = None
    career_goals: Optional[List[str]] = None
    preferred_departments: Optional[List[str]] = None
    internal_mobility_interest: bool = True
    completed_courses: Optional[List[str]] = None

class MultiAgentState(TypedDict):
    messages: List[BaseMessage]
    employee_data: Optional[EmployeeData]
    current_query: str
    context: Dict[str, Any]
    current_agent: str
    next_step: str
    agent_results: Dict[str, Any]

class MultiAgentOrchestrator:
    def __init__(self):
        self.llm = ChatOpenAI(
            api_key=os.environ["SCIBOX_API_KEY"],
            base_url="https://llm.t1v.scibox.tech/v1",
            model="Qwen2.5-72B-Instruct-AWQ",
            temperature=0.1,  # Низкая температура для детерминированных решений
            max_tokens=100
        )
        self.workflow = self._build_workflow()

    def _build_workflow(self) -> StateGraph:
        """Создание графа мультиагентной системы"""
        workflow = StateGraph(MultiAgentState)

        # Добавляем узлы
        workflow.add_node("route_request", self.route_request)
        workflow.add_node("search_courses", self.search_courses)
        workflow.add_node("search_jobs", self.search_jobs)
        workflow.add_node("comprehensive_analysis", self.comprehensive_analysis)
        workflow.add_node("process_results", self.process_results)

        # Устанавливаем точку входа
        workflow.set_entry_point("route_request")

        # Добавляем условные переходы на основе решения агента-роутера
        workflow.add_conditional_edges(
            "route_request",
            self.intelligent_router,
            {
                "courses": "search_courses",
                "jobs": "search_jobs",
                "comprehensive": "comprehensive_analysis",
                "end": END
            }
        )

        # Добавляем прямые переходы
        workflow.add_edge("search_courses", "process_results")
        workflow.add_edge("search_jobs", "process_results")
        workflow.add_edge("comprehensive_analysis", "process_results")
        workflow.add_edge("process_results", END)

        return workflow.compile()

    def route_request(self, state: MultiAgentState) -> Dict[str, Any]:
        """Маршрутизация запроса (просто передаем состояние дальше)"""
        return state

    def intelligent_router(self, state: MultiAgentState) -> str:
        """Интеллектуальный роутер на основе LLM"""
        query = state["current_query"]
        employee = state["employee_data"]

        # Создаем промпт для принятия решения
        system_prompt = """Ты интеллектуальный роутер в системе карьерного развития.
Твоя задача - проанализировать запрос сотрудника и определить, какие агенты нужно запустить.

Доступные агенты:
1. courses_agent - подбор обучающих курсов
2. jobs_agent - поиск внутренних вакансий
3. comprehensive - комплексный анализ (оба агента)

Верни ТОЛЬКО одно из следующих значений:
- "courses" - если запрос о обучении, курсах, навыках
- "jobs" - если запрос о вакансиях, работе, должностях
- "comprehensive" - если запрос комплексный или о карьерном развитии
- "end" - если запрос не относится к карьерному развитию

Не добавляй никаких пояснений, только одно слово из списка выше."""

        user_prompt = f"""
ЗАПРОС СОТРУДНИКА: {query}

ДАННЫЕ СОТРУДНИКА:
- Должность: {employee.position}
- Отдел: {employee.department}
- Навыки: {', '.join(employee.skills)}
- Цели: {employee.career_goals or 'Не указаны'}

Какой агент(ы) запустить? Верни только одно слово: courses, jobs, comprehensive или end."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        try:
            # Получаем решение от LLM
            response = self.llm.invoke(messages)
            decision = response.content.strip().lower()

            # Валидируем решение
            valid_decisions = {"courses", "jobs", "comprehensive", "end"}
            if decision in valid_decisions:
                print(f"🤖 Роутер принял решение: {decision}")
                return decision
            else:
                print(f"⚠️  Неизвестное решение роутера: {decision}, используем comprehensive")
                return "comprehensive"

        except Exception as e:
            print(f"❌ Ошибка роутера: {e}, используем comprehensive")
            return "comprehensive"

    def search_courses(self, state: MultiAgentState) -> Dict[str, Any]:
        """Запуск агента курсов"""
        print("🎓 Запускаем агент курсов...")

        courses_state = CoursesAgentState(
            messages=state["messages"],
            employee_data=state["employee_data"],
            query=state["current_query"],
            relevant_courses=[],
            context=state["context"],
            next_step="process_courses_request"
        )

        result = courses_agent_graph.invoke(courses_state)
        final_response = result["messages"][-1].content
        response_data = json.loads(final_response)

        return {
            **state,
            "current_agent": "courses_agent",
            "next_step": "process_results",
            "agent_results": {"courses": response_data}
        }

    def search_jobs(self, state: MultiAgentState) -> Dict[str, Any]:
        """Запуск агента вакансий"""
        print("💼 Запускаем агент вакансий...")

        jobs_state = JobsAgentState(
            messages=state["messages"],
            employee_data=state["employee_data"],
            query=state["current_query"],
            relevant_vacancies=[],
            context=state["context"],
            next_step="process_internal_jobs_request"
        )

        result = internal_jobs_agent_graph.invoke(jobs_state)
        final_response = result["messages"][-1].content
        response_data = json.loads(final_response)

        return {
            **state,
            "current_agent": "jobs_agent",
            "next_step": "process_results",
            "agent_results": {"jobs": response_data}
        }

    def comprehensive_analysis(self, state: MultiAgentState) -> Dict[str, Any]:
        """Комплексный анализ - запуск обоих агентов"""
        print("🔍 Запускаем комплексный анализ...")

        # Запускаем агент курсов
        courses_state = CoursesAgentState(
            messages=state["messages"],
            employee_data=state["employee_data"],
            query=state["current_query"],
            relevant_courses=[],
            context=state["context"],
            next_step="process_courses_request"
        )
        courses_result = courses_agent_graph.invoke(courses_state)
        courses_final = courses_result["messages"][-1].content
        courses_data = json.loads(courses_final)

        # Запускаем агент вакансий
        jobs_state = JobsAgentState(
            messages=state["messages"],
            employee_data=state["employee_data"],
            query=state["current_query"],
            relevant_vacancies=[],
            context=state["context"],
            next_step="process_internal_jobs_request"
        )
        jobs_result = internal_jobs_agent_graph.invoke(jobs_state)
        jobs_final = jobs_result["messages"][-1].content
        jobs_data = json.loads(jobs_final)

        return {
            **state,
            "current_agent": "comprehensive_agent",
            "next_step": "process_results",
            "agent_results": {
                "courses": courses_data,
                "jobs": jobs_data
            }
        }

    def process_results(self, state: MultiAgentState) -> Dict[str, Any]:
        """Обработка и форматирование результатов"""
        results = state.get("agent_results", {})

        if "courses" in results and "jobs" in results:
            courses_data = results["courses"]
            jobs_data = results["jobs"]

            report = f"""## 🎯 Комплексный анализ карьерного развития

### 📚 Рекомендации по обучению:
{courses_data['recommendation']}

### 💼 Рекомендации по внутренним вакансиям:
{jobs_data['recommendation']}

### 🎓 Доступные курсы ({len(courses_data['relevant_courses'])}):
""" + "\n".join([f"• {course['title']} ({course['level']})" for course in courses_data['relevant_courses'][:3]]) + """

### 🏢 Доступные вакансии ({len(jobs_data['internal_vacancies'])}):
""" + "\n".join([f"• {vacancy['title']} в {vacancy['department']}" for vacancy in jobs_data['internal_vacancies'][:3]])

        elif "courses" in results:
            courses_data = results["courses"]
            report = f"""## 📚 Рекомендации по обучению

{courses_data['recommendation']}

### 🎓 Доступные курсы ({len(courses_data['relevant_courses'])}):
""" + "\n".join([f"• {course['title']} ({course['level']}, {course['duration_hours']}ч)" for course in courses_data['relevant_courses']])

        elif "jobs" in results:
            jobs_data = results["jobs"]
            report = f"""## 💼 Рекомендации по внутренним вакансиям

{jobs_data['recommendation']}

### 🏢 Доступные вакансии ({len(jobs_data['internal_vacancies'])}):
""" + "\n".join([f"• {vacancy['title']} в {vacancy['department']} (Менеджер: {vacancy['manager']})" for vacancy in jobs_data['internal_vacancies']])

        else:
            report = "❌ Не удалось получить рекомендации. Пожалуйста, уточните ваш запрос."

        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=report)],
            "next_step": "end"
        }

def main():
    """Основная функция для тестирования системы"""
    orchestrator = MultiAgentOrchestrator()

    employee = EmployeeData(
        id="emp123",
        name="Иван Петров",
        position="Data Scientist",
        skills=["Python", "Машинное обучение", "Статистика", "SQL", "Django"],
        department="Data Analytics",
        experience_years=3,
        current_project="Анализ пользовательского поведения",
        career_goals=["Перейти в AI Research", "Развиваться в области ML Engineering"],
        preferred_departments=["AI Research Lab", "Data Infrastructure"],
        internal_mobility_interest=True
    )

    # Более разнообразные тестовые запросы
    test_queries = [
        "Какие курсы по машинному обучению вы рекомендуете?",
        "Есть ли вакансии в отделе AI Research?",
        "Хочу сменить должность на senior data scientist",
        "Помогите составить план развития карьеры",
        "Какие навыки мне нужно прокачать для перехода в ML Engineering?",
        "Ищу временные проекты в другом отделе",
        "Какие возможности для роста есть в компании?",
        "Хочу изучить Python глубже и найти новую работу",
        "Есть ли курсы по управлению проектами?",
        "Ищу менторскую программу или стажировку"
    ]

    print("🚀 Запуск интеллектуальной мультиагентной системы\n")

    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*70}")
        print(f"ТЕСТ {i}: {query}")
        print(f"{'='*70}")

        initial_state = MultiAgentState(
            messages=[HumanMessage(content=query)],
            employee_data=employee,
            current_query=query,
            context={},
            current_agent="",
            next_step="route_request",
            agent_results={}
        )

        try:
            result = orchestrator.workflow.invoke(initial_state)
            final_response = result["messages"][-1].content
            print(final_response)
            print("\n" + "─" * 70)

        except Exception as e:
            print(f"❌ Ошибка: {e}")

if __name__ == "__main__":
    main()
