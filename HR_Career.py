from typing import List, Dict, Any, Optional, TypedDict
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from pydantic import BaseModel
import os
import json

# Импортируем ваших агентов (предполагая, что они в отдельных файлах)
from EmployyeSearch_wf import EmployeeSearchAgent, InternalVacancy, EmployeeData
from Career_trek import MultiAgentOrchestrator, EmployeeData as OrchestratorEmployeeData

os.environ["SCIBOX_API_KEY"] = "sk-qni-rrXVfauvuZJU-ibZnA"

class UnifiedAgentState(TypedDict):
    messages: List[BaseMessage]
    employee_data: Optional[EmployeeData]
    vacancy_data: Optional[InternalVacancy]
    current_query: str
    context: Dict[str, Any]
    current_agent: str
    next_step: str
    agent_results: Dict[str, Any]
    search_type: str  # "employee_search" или "career_development"

class UnifiedAgentOrchestrator:
    def __init__(self, employees_data: List[EmployeeData]):
        self.llm = ChatOpenAI(
            api_key=os.environ["SCIBOX_API_KEY"],
            base_url="https://llm.t1v.scibox.tech/v1",
            model="Qwen2.5-72B-Instruct-AWQ",
            temperature=0.1,
            max_tokens=100
        )

        # Инициализируем обоих агентов
        self.search_agent = EmployeeSearchAgent(employees_data, os.environ["SCIBOX_API_KEY"])
        self.career_agent = MultiAgentOrchestrator()

        self.workflow = self._build_workflow()

    def _build_workflow(self) -> StateGraph:
        """Создание графа унифицированной системы"""
        workflow = StateGraph(UnifiedAgentState)

        # Добавляем узлы
        workflow.add_node("classify_request", self.classify_request)
        workflow.add_node("process_employee_search", self.process_employee_search)
        workflow.add_node("process_career_development", self.process_career_development)
        workflow.add_node("format_final_response", self.format_final_response)

        # Устанавливаем точку входа
        workflow.set_entry_point("classify_request")

        # Добавляем условные переходы
        workflow.add_conditional_edges(
            "classify_request",
            self.determine_next_step,
            {
                "employee_search": "process_employee_search",
                "career_development": "process_career_development",
                "end": END
            }
        )

        # Добавляем прямые переходы
        workflow.add_edge("process_employee_search", "format_final_response")
        workflow.add_edge("process_career_development", "format_final_response")
        workflow.add_edge("format_final_response", END)

        return workflow.compile()

    def classify_request(self, state: UnifiedAgentState) -> Dict[str, Any]:
        """Классификация запроса для определения типа поиска"""
        query = state["current_query"]
        employee = state["employee_data"]
        vacancy = state["vacancy_data"]

        # Если есть данные вакансии, это явно поиск сотрудников
        if vacancy:
            return {**state, "search_type": "employee_search"}

        # Используем LLM для классификации запроса
        system_prompt = """Ты классификатор запросов в HR-системе. Определи тип запроса:

Доступные типы:
1. employee_search - поиск сотрудников для вакансии (запросы от менеджеров/HR)
2. career_development - развитие карьеры сотрудника (запросы от сотрудников)
3. end - запрос не относится к системе

Верни ТОЛЬКО одно слово: employee_search, career_development или end.

Примеры:
- "Найди подходящих кандидатов на вакансию Data Scientist" → employee_search
- "Ищу курсы для развития навыков" → career_development
- "Ищу вакансии в отделе AI Research" → career_development
- "Какая погода сегодня?" → end"""

        user_prompt = f"""
ЗАПРОС: {query}

ДАННЫЕ:
- Сотрудник: {employee.name if employee else 'Не указан'}
- Должность: {employee.position if employee else 'Не указана'}
- Вакансия: {vacancy.title if vacancy else 'Не указана'}

Определи тип запроса. Верни только одно слово."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        try:
            response = self.llm.invoke(messages)
            search_type = response.content.strip().lower()

            valid_types = {"employee_search", "career_development", "end"}
            if search_type not in valid_types:
                search_type = "career_development"  # fallback

            print(f"🔍 Классифицирован запрос как: {search_type}")
            return {**state, "search_type": search_type}

        except Exception as e:
            print(f"❌ Ошибка классификации: {e}")
            return {**state, "search_type": "career_development"}

    def determine_next_step(self, state: UnifiedAgentState) -> str:
        """Определение следующего шага на основе классификации"""
        search_type = state.get("search_type", "career_development")
        return search_type

    def process_employee_search(self, state: UnifiedAgentState) -> Dict[str, Any]:
        """Обработка поиска сотрудников для вакансии"""
        print("👥 Запускаем агент поиска сотрудников...")

        vacancy = state["vacancy_data"]
        if not vacancy:
            return {
                **state,
                "agent_results": {"error": "Данные вакансии отсутствуют"},
                "next_step": "format_final_response"
            }

        try:
            # Запускаем агент поиска сотрудников
            result = self.search_agent.search_for_vacancy(vacancy)

            return {
                **state,
                "agent_results": {"employee_search": result},
                "next_step": "format_final_response"
            }

        except Exception as e:
            print(f"❌ Ошибка поиска сотрудников: {e}")
            return {
                **state,
                "agent_results": {"error": f"Ошибка поиска: {str(e)}"},
                "next_step": "format_final_response"
            }

    def process_career_development(self, state: UnifiedAgentState) -> Dict[str, Any]:
        """Обработка запросов развития карьеры"""
        print("🎯 Запускаем агент развития карьеры...")

        employee = state["employee_data"]
        if not employee:
            return {
                **state,
                "agent_results": {"error": "Данные сотрудника отсутствуют"},
                "next_step": "format_final_response"
            }

        try:
            # Конвертируем EmployeeData в формат, ожидаемый career агентом
            career_employee = OrchestratorEmployeeData(
                id=employee.id,
                name=employee.name,
                position=employee.position,
                skills=employee.skills,
                department=employee.department,
                experience_years=3,  # default value
                current_project=employee.current_project,
                career_goals=employee.career_goals or [],
                preferred_departments=employee.preferred_departments or [],
                internal_mobility_interest=employee.internal_mobility_interest,
                completed_courses=employee.completed_courses or []
            )

            # Создаем состояние для career агента
            initial_state = {
                "messages": [HumanMessage(content=state["current_query"])],
                "employee_data": career_employee,
                "current_query": state["current_query"],
                "context": state["context"],
                "current_agent": "",
                "next_step": "route_request",
                "agent_results": {}
            }

            # Запускаем career агент
            result = self.career_agent.workflow.invoke(initial_state)
            final_response = result["messages"][-1].content

            return {
                **state,
                "agent_results": {"career_development": final_response},
                "next_step": "format_final_response"
            }

        except Exception as e:
            print(f"❌ Ошибка развития карьеры: {e}")
            return {
                **state,
                "agent_results": {"error": f"Ошибка развития карьеры: {str(e)}"},
                "next_step": "format_final_response"
            }

    def format_final_response(self, state: UnifiedAgentState) -> Dict[str, Any]:
        """Форматирование финального ответа"""
        results = state.get("agent_results", {})
        search_type = state.get("search_type", "career_development")

        if "error" in results:
            response = f"❌ Ошибка: {results['error']}"

        elif search_type == "employee_search" and "employee_search" in results:
            response = results["employee_search"]

        elif search_type == "career_development" and "career_development" in results:
            response = results["career_development"]

        else:
            response = "Не удалось обработать запрос. Пожалуйста, уточните ваш запрос."

        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=response)],
            "next_step": "end"
        }

    def process_query(self, query: str, employee_data: Optional[EmployeeData] = None,
                     vacancy_data: Optional[InternalVacancy] = None) -> str:
        """Упрощенный интерфейс для обработки запросов"""
        initial_state = UnifiedAgentState(
            messages=[HumanMessage(content=query)],
            employee_data=employee_data,
            vacancy_data=vacancy_data,
            current_query=query,
            context={},
            current_agent="",
            next_step="classify_request",
            agent_results={},
            search_type=""
        )

        try:
            result = self.workflow.invoke(initial_state)
            return result["messages"][-1].content

        except Exception as e:
            return f"Ошибка обработки запроса: {str(e)}"

# Пример использования
def main():
    # Подготовка тестовых данных
    employees = [
        EmployeeData(
            id="1",
            name="Иван Петров",
            position="Data Scientist",
            skills=["Python", "ML", "SQL"],
            department="Data Analytics",
            career_goals=["Senior DS", "Team Lead"],
            internal_mobility_interest=True
        ),
        EmployeeData(
            id="2",
            name="Мария Сидорova",
            position="Backend Developer",
            skills=["Java", "Spring", "SQL"],
            department="Engineering",
            career_goals=["Tech Lead"],
            internal_mobility_interest=False
        )
    ]

    # Создаем оркестратор
    orchestrator = UnifiedAgentOrchestrator(employees)

    # Тестовые запросы разных типов
    test_cases = [
        # Запросы развития карьеры (от сотрудников)
        {
            "query": "Какие курсы по машинному обучению мне пройти?",
            "employee": employees[0],
            "vacancy": None
        },
        {
            "query": "Ищу вакансии в отделе AI Research",
            "employee": employees[0],
            "vacancy": None
        },
        # Запросы поиска сотрудников (от менеджеров/HR)
        {
            "query": "Найди кандидатов на вакансию Data Scientist",
            "employee": None,
            "vacancy": InternalVacancy(
                id="vac1",
                title="Senior Data Scientist",
                department="AI Research",
                project="ML Platform",
                manager="Петр Иванов",
                description="Разработка ML моделей",
                required_skills=["Python", "ML", "Deep Learning"],
                preferred_skills=["TensorFlow", "PyTorch"],
                location="Москва",
                level="senior",
                cross_department=True
            )
        }
    ]

    print("🚀 Запуск унифицированной HR-системы\n")

    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'='*70}")
        print(f"ТЕСТ {i}: {test_case['query']}")
        print(f"{'='*70}")

        result = orchestrator.process_query(
            query=test_case["query"],
            employee_data=test_case["employee"],
            vacancy_data=test_case["vacancy"]
        )

        print(result)
        print("\n" + "─" * 70)

if __name__ == "__main__":
    main()
