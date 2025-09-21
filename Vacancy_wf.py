from typing import List, Dict, Any, Optional, TypedDict, Tuple
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from pydantic import BaseModel
import os
import json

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

class InternalVacancy(BaseModel):
    id: str
    title: str
    department: str
    project: str
    manager: str
    description: str
    required_skills: List[str]
    preferred_skills: List[str]
    location: str
    level: str
    duration_months: Optional[int] = None
    is_temporary: bool = False
    cross_department: bool = False

class ScoredVacancy:
    """Вспомогательный класс для вакансий с оценкой"""
    def __init__(self, vacancy: InternalVacancy, score: float):
        self.vacancy = vacancy
        self.score = score

class AgentState(TypedDict):
    messages: List[BaseMessage]
    employee_data: Optional[EmployeeData]
    query: str
    relevant_vacancies: List[InternalVacancy]
    context: Dict[str, Any]
    next_step: str

class InternalJobDatabase:
    def __init__(self):
        self.vacancies = [
            InternalVacancy(
                id="int001",
                title="Senior Data Scientist",
                department="AI Research Lab",
                project="Разработка рекомендательной системы",
                manager="Мария Иванова",
                description="Разработка и внедрение ML моделей для системы рекомендаций продуктов",
                required_skills=["Python", "Машинное обучение", "SQL", "Статистика"],
                preferred_skills=["Recommendation Systems", "TensorFlow", "A/B testing"],
                location="Главный офис",
                level="Senior",
                duration_months=24,
                is_temporary=False,
                cross_department=True
            ),
            InternalVacancy(
                id="int002",
                title="Tech Lead Python Developer",
                department="Platform Development",
                project="Миграция на микросервисную архитектуру",
                manager="Алексей Смирнов",
                description="Руководство командой разработки и архитектурное проектирование",
                required_skills=["Python", "Django", "Microservices", "Leadership"],
                preferred_skills=["Kubernetes", "Docker", "CI/CD", "Team Management"],
                location="Технопарк",
                level="Lead",
                duration_months=18,
                is_temporary=False,
                cross_department=False
            ),
            InternalVacancy(
                id="int003",
                title="MLOps Engineer",
                department="Data Infrastructure",
                project="Автоматизация ML пайплайнов",
                manager="Дмитрий Козлов",
                description="Развертывание и обслуживание ML инфраструктуры",
                required_skills=["Python", "MLOps", "Docker", "Kubernetes"],
                preferred_skills=["Airflow", "MLflow", "AWS", "Monitoring"],
                location="Удаленно",
                level="Middle+",
                duration_months=12,
                is_temporary=True,
                cross_department=True
            ),
            InternalVacancy(
                id="int004",
                title="Data Analyst",
                department="Business Analytics",
                project="Анализ эффективности маркетинга",
                manager="Елена Петрова",
                description="Анализ данных и построение дашбордов для отдела маркетинга",
                required_skills=["SQL", "Python", "Tableau", "Excel"],
                preferred_skills=["Power BI", "Statistics", "Marketing Analytics"],
                location="Бизнес-центр",
                level="Middle",
                duration_months=None,
                is_temporary=False,
                cross_department=False
            ),
            InternalVacancy(
                id="int005",
                title="Backend Developer",
                department="E-commerce",
                project="Развитие платформы онлайн-продаж",
                manager="Сергей Волков",
                description="Разработка backend для высоконагруженной e-commerce платформы",
                required_skills=["Java", "Spring", "PostgreSQL", "Redis"],
                preferred_skills=["Kafka", "Elasticsearch", "Performance Optimization"],
                location="ИТ-центр",
                level="Senior",
                duration_months=36,
                is_temporary=False,
                cross_department=True
            ),
            InternalVacancy(
                id="int006",
                title="Product Manager",
                department="Product Development",
                project="Запуск нового мобильного приложения",
                manager="Анна Сидорова",
                description="Управление продуктом от идеи до запуска",
                required_skills=["Product Management", "Agile", "Analytics", "Communication"],
                preferred_skills=["UX/UI", "Market Research", "Project Management"],
                location="Главный офис",
                level="Middle+",
                duration_months=24,
                is_temporary=False,
                cross_department=True
            )
        ]

    def search_vacancies(self, query: str, employee_skills: List[str], employee_department: str) -> List[InternalVacancy]:
        """Поиск внутренних вакансий по запросу и навыкам сотрудника"""
        query_terms = query.lower().split()
        scored_vacancies = []

        for vacancy in self.vacancies:
            # Проверяем соответствие в названии, описании и отделе
            vacancy_text = f"{vacancy.title} {vacancy.description} {vacancy.department} {vacancy.project}".lower()

            # Ищем совпадение хотя бы с одним термином из запроса
            matches_query = any(term in vacancy_text for term in query_terms if len(term) > 2)

            # Проверяем соответствие навыков
            matching_skills = [skill for skill in employee_skills if skill in vacancy.required_skills]
            skills_match_ratio = len(matching_skills) / len(vacancy.required_skills) if vacancy.required_skills else 0

            # Учитываем кросс-департаментные возможности
            same_department = vacancy.department == employee_department
            cross_department_boost = 1.2 if vacancy.cross_department else 1.0

            # Если есть совпадение с запросом и хотя бы 40% требуемых навыков
            if matches_query and skills_match_ratio >= 0.4:
                # Рассчитываем оценку
                score = skills_match_ratio * (1.5 if same_department else cross_department_boost)
                scored_vacancies.append(ScoredVacancy(vacancy, score))

        # Сортируем по релевантности
        scored_vacancies.sort(key=lambda x: x.score, reverse=True)
        relevant_vacancies = [sv.vacancy for sv in scored_vacancies]

        # Если после фильтрации нет вакансий, ищем по навыкам
        if not relevant_vacancies:
            scored_vacancies = []
            for vacancy in self.vacancies:
                matching_skills = [skill for skill in employee_skills if skill in vacancy.required_skills]
                if matching_skills:
                    same_department = vacancy.department == employee_department
                    cross_department_boost = 1.2 if vacancy.cross_department else 1.0
                    score = len(matching_skills) / len(vacancy.required_skills) * (1.5 if same_department else cross_department_boost)
                    scored_vacancies.append(ScoredVacancy(vacancy, score))

            scored_vacancies.sort(key=lambda x: x.score, reverse=True)
            relevant_vacancies = [sv.vacancy for sv in scored_vacancies]

        return relevant_vacancies[:5]

# Инициализация базы данных внутренних вакансий
internal_job_db = InternalJobDatabase()

def internal_jobs_agent(state: AgentState) -> Dict[str, Any]:
    """Субагент для подбора внутренних вакансий в контуре"""

    # Извлекаем данные из состояния
    employee_data = state["employee_data"]
    query = state["query"]
    current_messages = state["messages"]

    if not employee_data:
        raise ValueError("Данные сотрудника не предоставлены")

    # Ищем релевантные внутренние вакансии
    relevant_vacancies = internal_job_db.search_vacancies(
        query,
        employee_data.skills,
        employee_data.department
    )

    # Формируем детальную информацию о вакансиях для промпта
    vacancies_info = []
    for vacancy in relevant_vacancies:
        # Анализ соответствия навыков
        matching_required = [skill for skill in vacancy.required_skills
                           if skill in employee_data.skills]
        matching_preferred = [skill for skill in vacancy.preferred_skills
                            if skill in employee_data.skills]

        skills_match = f"Совпадение обязательных навыков: {len(matching_required)}/{len(vacancy.required_skills)}"
        if matching_preferred:
            skills_match += f", предпочтительных: {len(matching_preferred)}"

        # Информация о проекте и менеджере
        project_info = f"Проект: {vacancy.project}"
        if vacancy.duration_months:
            project_info += f" ({vacancy.duration_months} мес.)"
        if vacancy.is_temporary:
            project_info += " [Временная позиция]"

        vacancies_info.append(
            f"Вакансия ID: {vacancy.id}\n"
            f"Должность: {vacancy.title}\n"
            f"Отдел: {vacancy.department}\n"
            f"Менеджер: {vacancy.manager}\n"
            f"{project_info}\n"
            f"Описание: {vacancy.description}\n"
            f"Локация: {vacancy.location}\n"
            f"Уровень: {vacancy.level}\n"
            f"Кросс-департамент: {'Да' if vacancy.cross_department else 'Нет'}\n"
            f"Обязательные навыки: {', '.join(vacancy.required_skills)}\n"
            f"Предпочтительные навыки: {', '.join(vacancy.preferred_skills)}\n"
            f"{skills_match}\n"
            f"---"
        )

    system_prompt = f"""Ты эксперт по внутреннему подбору и карьерному развитию в компании.
На основе запроса пользователя и данных сотрудника подбери наиболее релевантные ВНУТРЕННИЕ ВАКАНСИИ ИЗ ПРЕДОСТАВЛЕННОГО СПИСКА.

ДАННЫЕ СОТРУДНИКА:
- Имя: {employee_data.name}
- Текущая должность: {employee_data.position}
- Текущий отдел: {employee_data.department}
- Опыт в компании: {employee_data.experience_years} лет
- Текущий проект: {employee_data.current_project or 'Не указан'}
- Навыки: {', '.join(employee_data.skills)}
- Цели развития: {employee_data.career_goals or 'Не указаны'}
- Интерес к внутренней мобильности: {'Да' if employee_data.internal_mobility_interest else 'Нет'}

ДОСТУПНЫЕ ВНУТРЕННИЕ ВАКАНСИИ (выбирай ТОЛЬКО из этого списка):
{chr(10).join(vacancies_info)}

ЗАПРОС ПОЛЬЗОВАТЕЛЯ: {query}

ВНИМАНИЕ! ТЫ ДОЛЖЕН:
1. Выбирать вакансии ТОЛЬКО из предоставленного списка внутренних позиций
2. Учитывать текущий отдел сотрудника и возможность кросс-департаментного перехода
3. Анализировать соответствие навыков и опыта требованиям вакансии
4. Учитывать карьерные цели сотрудника и интерес к внутренней мобильности
5. Предлагать вакансии, которые способствуют профессиональному росту внутри компании
6. Учитывать тип позиции (постоянная/временная) и длительность проекта
7. Рекомендовать только те вакансии, которые соответствуют запросу

Предоставь обоснованный ответ с рекомендациями, указав конкретные внутренние вакансии из списка выше."""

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
        temperature=0.3,
        max_tokens=600
    )

    # Получаем ответ от LLM
    response = llm.invoke(messages)

    # Обновляем состояние
    new_messages = current_messages + [response]

    return {
        "messages": new_messages,
        "relevant_vacancies": relevant_vacancies,
        "next_step": "internal_jobs_recommendation_complete"
    }

def router(state: AgentState) -> str:
    """Определяет следующий шаг в workflow"""
    next_step = state.get("next_step", "")

    if next_step == "process_internal_jobs_request":
        return "internal_jobs_agent"
    elif next_step == "internal_jobs_recommendation_complete":
        return "format_output"
    else:
        return "end"

def format_output(state: AgentState) -> Dict[str, Any]:
    """Форматирует финальный вывод"""
    last_message = state["messages"][-1].content
    vacancies_list = [vacancy.dict() for vacancy in state["relevant_vacancies"]]

    # Создаем структурированный ответ
    formatted_response = {
        "recommendation": last_message,
        "internal_vacancies": vacancies_list,
        "employee_id": state["employee_data"].id if state["employee_data"] else None,
        "query": state["query"],
        "match_analysis": {
            "total_vacancies_found": len(vacancies_list),
            "cross_department_opportunities": any(vacancy['cross_department'] for vacancy in vacancies_list),
            "skills_match_summary": "Анализ соответствия навыков завершен"
        }
    }

    return {
        "messages": state["messages"] + [AIMessage(content=json.dumps(formatted_response, ensure_ascii=False))],
        "next_step": "end"
    }

# Создаем граф
workflow = StateGraph(AgentState)

# Добавляем узлы
workflow.add_node("internal_jobs_agent", internal_jobs_agent)
workflow.add_node("format_output", format_output)

# Устанавливаем точку входа
workflow.set_entry_point("internal_jobs_agent")

# Добавляем условные переходы
workflow.add_conditional_edges(
    "internal_jobs_agent",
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
internal_jobs_agent_graph = workflow.compile()

def main():
    # Пример данных сотрудника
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

    # Инициализируем состояние
    initial_state = {
        "messages": [
            HumanMessage(content="Ищу возможности для внутреннего перехода в области data science")
        ],
        "employee_data": employee,
        "query": "data scientist машинное обучение внутренняя вакансия",
        "relevant_vacancies": [],
        "context": {},
        "next_step": "process_internal_jobs_request"
    }

    # Запускаем агент
    result = internal_jobs_agent_graph.invoke(initial_state)

    # Извлекаем и парсим финальный ответ
    final_response = result["messages"][-1].content
    response_data = json.loads(final_response)

    print("Рекомендация по внутренним вакансиям:")
    print(response_data["recommendation"])
    print(f"\nНайдено внутренних вакансий: {response_data['match_analysis']['total_vacancies_found']}")
    print(f"Кросс-департаментные возможности: {'Да' if response_data['match_analysis']['cross_department_opportunities'] else 'Нет'}")
    print("\nПодобранные внутренние вакансии:")
    for vacancy in response_data["internal_vacancies"]:
        print(f"- {vacancy['title']} в {vacancy['department']} (Менеджер: {vacancy['manager']})")

if __name__ == "__main__":
    main()

# Экспортируем тип состояния для импорта
__all__ = ['internal_jobs_agent_graph', 'JobsAgentState']
