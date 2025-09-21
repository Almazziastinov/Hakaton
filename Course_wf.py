from typing import List, Dict, Any, Optional, TypedDict
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import StateGraph, END
from pydantic import BaseModel
import os
import json

import os

os.environ["SCIBOX_API_KEY"] = "sk-qni-rrXVfauvuZJU-ibZnA"

class EmployeeData(BaseModel):
    id: str
    name: str
    position: str
    skills: List[str]
    department: str
    career_goals: Optional[List[str]] = None
    completed_courses: Optional[List[str]] = None

class Course(BaseModel):
    id: str
    title: str
    description: str
    category: str
    level: str
    duration_hours: int
    required_skills: List[str]

class AgentState(TypedDict):
    messages: List[BaseMessage]
    employee_data: Optional[EmployeeData]
    query: str
    relevant_courses: List[Course]
    context: Dict[str, Any]
    next_step: str

class CourseDatabase:
    def __init__(self):
        self.courses = [
            Course(
                id="py101",
                title="Python для начинающих",
                description="Основы программирования на Python",
                category="Программирование",
                level="Начальный",
                duration_hours=40,
                required_skills=[]
            ),
            Course(
                id="ml-advanced",
                title="Продвинутое машинное обучение",
                description="Глубокое обучение и нейронные сети",
                category="Data Science",
                level="Продвинутый",
                duration_hours=60,
                required_skills=["Python", "Статистика", "Машинное обучение"]
            ),
            Course(
                id="leadership",
                title="Лидерство и управление командой",
                description="Развитие лидерских качеств",
                category="Менеджмент",
                level="Средний",
                duration_hours=30,
                required_skills=["Коммуникация"]
            ),
            Course(
                id="sql-basics",
                title="Основы SQL и баз данных",
                description="Работа с реляционными базами данных",
                category="Базы данных",
                level="Начальный",
                duration_hours=25,
                required_skills=[]
            ),
            Course(
                id="cloud-aws",
                title="AWS Cloud Practitioner",
                description="Основы облачных технологий AWS",
                category="Cloud",
                level="Средний",
                duration_hours=35,
                required_skills=["Основы сетей"]
            )
        ]

    def search_courses(self, query: str, employee_skills: List[str]) -> List[Course]:
        """Предварительная фильтрация курсов по соответствию запросу"""
        query_terms = query.lower().split()
        relevant_courses = []

        for course in self.courses:
            # Проверяем соответствие в названии, описании и категории
            course_text = f"{course.title} {course.description} {course.category}".lower()

            # Ищем совпадение хотя бы с одним термином из запроса
            matches_query = any(term in course_text for term in query_terms if len(term) > 2)

            # Если есть совпадение с запросом, добавляем курс
            if matches_query:
                relevant_courses.append(course)

        # Если после фильтрации нет курсов, возвращаем все (на случай слишком строгого запроса)
        if not relevant_courses:
            return self.courses

        return relevant_courses

# Инициализация базы данных курсов
course_db = CourseDatabase()

def courses_agent(state: AgentState) -> Dict[str, Any]:
    """Субагент для подбора релевантных курсов"""

    # Извлекаем данные из состояния
    employee_data = state["employee_data"]
    query = state["query"]
    current_messages = state["messages"]

    if not employee_data:
        raise ValueError("Данные сотрудника не предоставлены")

    # Ищем релевантные курсы
    relevant_courses = course_db.search_courses(query, employee_data.skills)

# Формируем детальную информацию о курсах для промпта
    courses_info = []
    for course in relevant_courses:
        # Определяем статус навыков
        if course.required_skills:
            missing_skills = [skill for skill in course.required_skills
                             if skill not in employee_data.skills]
            skills_status = f"Требуемые навыки: {', '.join(course.required_skills)}"
            if missing_skills:
                skills_status += f" (Отсутствуют: {', '.join(missing_skills)})"
            else:
                skills_status += " (Все навыки есть)"
        else:
            skills_status = "Требуемые навыки: Не требуются"

        courses_info.append(
            f"Курс ID: {course.id}\n"
            f"Название: {course.title}\n"
            f"Описание: {course.description}\n"
            f"Категория: {course.category}\n"
            f"Уровень: {course.level}\n"
            f"{skills_status}\n"
            f"Длительность: {course.duration_hours} часов\n"
            f"---"
        )

    system_prompt = f"""Ты эксперт по подбору образовательных курсов.
   На основе запроса пользователя и данных сотрудника подбери наиболее релевантные курсы ИЗ ПРЕДОСТАВЛЕННОГО СПИСКА.

   ДАННЫЕ СОТРУДНИКА:
    - Имя: {employee_data.name}
    - Должность: {employee_data.position}
    - Навыки: {', '.join(employee_data.skills)}
    - Отдел: {employee_data.department}
    - Цели развития: {employee_data.career_goals or 'Не указаны'}

    ДОСТУПНЫЕ КУРСЫ (выбирай ТОЛЬКО из этого списка):
    {chr(10).join(courses_info)}

    ЗАПРОС ПОЛЬЗОВАТЕЛЯ: {query}

    ВНИМАНИЕ! ТЫ ДОЛЖЕН:
    1. Выбирать курсы ТОЛЬКО из предоставленного списка
    2. НЕ предлагать курсы из сторонних ресурсов
    3. НЕ выдумывать несуществующие курсы
    4. Учитывать текущие навыки сотрудника и цели развития
    5. Рекомендовать только те курсы, которые соответствуют запросу

    Предоставь обоснованный ответ с рекомендациями, указав конкретные курсы из списка выше."""

    # Создаем сообщения для LLM
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Запрос: {query}")
    ]

    # Добавляем историю сообщений от родительского агента
    if current_messages:
        messages.extend(current_messages)

    # Инициализируем LLM клиент
    llm = ChatOpenAI(
        api_key=os.environ["SCIBOX_API_KEY"],
        base_url="https://llm.t1v.scibox.tech/v1",
        model="Qwen2.5-72B-Instruct-AWQ",
        temperature=0.3,  # Низкая температура для более детерминированных ответов
        max_tokens=500
    )

    # Получаем ответ от LLM
    response = llm.invoke(messages)

    # Обновляем состояние
    new_messages = current_messages + [response]

    return {
        "messages": new_messages,
        "relevant_courses": relevant_courses,
        "next_step": "courses_recommendation_complete"
    }

def router(state: AgentState) -> str:
    """Определяет следующий шаг в workflow"""
    next_step = state.get("next_step", "")

    if next_step == "process_courses_request":
        return "courses_agent"
    elif next_step == "courses_recommendation_complete":
        return "format_output"
    else:
        return "end"

def format_output(state: AgentState) -> Dict[str, Any]:
    """Форматирует финальный вывод"""
    last_message = state["messages"][-1].content
    courses_list = [course.dict() for course in state["relevant_courses"]]

    # Создаем структурированный ответ
    formatted_response = {
        "recommendation": last_message,
        "relevant_courses": courses_list,
        "employee_id": state["employee_data"].id if state["employee_data"] else None,
        "query": state["query"]
    }

    return {
        "messages": state["messages"] + [AIMessage(content=json.dumps(formatted_response, ensure_ascii=False))],
        "next_step": "end"
    }

# Создаем граф
workflow = StateGraph(AgentState)

# Добавляем узлы
workflow.add_node("courses_agent", courses_agent)
workflow.add_node("format_output", format_output)

# Устанавливаем точку входа
workflow.set_entry_point("courses_agent")

# Добавляем условные переходы
workflow.add_conditional_edges(
    "courses_agent",
    router,
    {
        "format_output": "format_output",
        "end": END
    }
)

workflow.add_conditional_edges(
    "format_output",
    router,
    {
        "end": END
    }
)

# Компилируем граф
courses_agent_graph = workflow.compile()




def main():
    # Пример данных сотрудника
    employee = EmployeeData(
        id="emp123",
        name="Иван Петров",
        position="Data Scientist",
        skills=["Python", "Машинное обучение", "Статистика", "SQL"],
        department="Data Analytics",
        career_goals=["Стать Senior Data Scientist", "Изучить глубокое обучение"]
    )

    # Инициализируем состояние
    initial_state = {
        "messages": [
            HumanMessage(content="Нужно подобрать курсы по машинному обучению")
        ],
        "employee_data": employee,
        "query": "курсы по машинному обучению и глубокому обучению",
        "relevant_courses": [],
        "context": {},
        "next_step": "process_courses_request"
    }

    # Запускаем агент
    result = courses_agent_graph.invoke(initial_state)

    # Извлекаем и парсим финальный ответ
    final_response = result["messages"][-1].content
    response_data = json.loads(final_response)

    print("Рекомендация:")
    print(response_data["recommendation"])
    print("\nПодобранные курсы:")
    for course in response_data["relevant_courses"]:
        print(f"- {course['title']} ({course['level']})")

if __name__ == "__main__":
    main()

# Экспортируем тип состояния для импорта
__all__ = ['courses_agent_graph', 'CoursesAgentState']



# chat_client = ChatOpenAI(
#     api_key=os.environ["SCIBOX_API_KEY"],
#     base_url="https://llm.t1v.scibox.tech/v1",
#     model="Qwen2.5-72B-Instruct-AWQ",
#     temperature=0.7,
#     max_tokens=512
# )

# # Простой запрос
# messages = [
#     SystemMessage(content="Ты дружелюбный помощник"),
#     HumanMessage(content="Расскажи анекдот про программистов")
# ]

# response = chat_client.invoke(messages)
# print(response.content)
