from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph
from langchain.schema import Document
from openai import OpenAI
import json
import re
from typing_extensions import TypedDict

# Модели данных
class EmployeeData(BaseModel):
    id: str
    name: str
    position: str
    skills: List[str]
    department: str
    current_project: Optional[str] = None
    career_goals: Optional[List[str]] = None
    preferred_departments: Optional[List[str]] = None
    internal_mobility_interest: bool = True
    completed_courses: Optional[List[str]] = None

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

# ИЗМЕНЕНО: Используем TypedDict вместо BaseModel для состояния
class AgentState(TypedDict):
    vacancy: InternalVacancy
    candidates: List[EmployeeData]
    filtered_candidates: List[EmployeeData]
    ranked_candidates: List[Dict[str, Any]]
    final_recommendation: Optional[str]
    search_criteria: Optional[Dict[str, Any]]
    search_query: Optional[str]

class SciBoxLLM:
    """Класс для работы с LLM сервисом SciBox"""

    def __init__(self, api_token: str, base_url: str = "https://llm.t1v.scibox.tech/v1"):
        self.client = OpenAI(
            api_key=api_token,
            base_url=base_url
        )
        self.model_name = "Qwen2.5-72B-Instruct-AWQ"

    def chat_completion(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Выполнение запроса к чат-модели"""
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=kwargs.get('temperature', 0.1),
                top_p=kwargs.get('top_p', 0.9),
                max_tokens=kwargs.get('max_tokens', 1024),
                stream=False
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Ошибка при запросе к LLM: {e}")
            return ""

class EmployeeSearchAgent:
    def __init__(self, employees_data: List[EmployeeData], api_token: str):
        self.employees = employees_data
        self.api_token = api_token
        self.llm = SciBoxLLM(api_token)
        self.graph = self._build_graph()

    def analyze_vacancy(self, state: AgentState) -> Dict[str, Any]:
        """Анализ вакансии и создание поискового запроса"""
        vacancy = state["vacancy"]

        messages = [
            {"role": "system", "content": "Ты HR-эксперт. Создай эффективный поисковый запрос для поиска сотрудников по вакансии. Верни только сам запрос без пояснений."},
            {"role": "user", "content": f"""
            Вакансия: {vacancy.title}
            Описание: {vacancy.description}
            Обязательные навыки: {', '.join(vacancy.required_skills)}
            Предпочтительные навыки: {', '.join(vacancy.preferred_skills)}
            Уровень: {vacancy.level}
            Департамент: {vacancy.department}

            Создай поисковый запрос который найдет подходящих сотрудников.
            """}
        ]

        search_query = self.llm.chat_completion(messages, temperature=0.1, max_tokens=200)

        return {
            "search_query": search_query.strip(),
            "search_criteria": {
                "required_skills": vacancy.required_skills,
                "preferred_skills": vacancy.preferred_skills,
                "level": vacancy.level,
                "department": vacancy.department,
                "cross_department": vacancy.cross_department
            }
        }

    def search_candidates(self, state: AgentState) -> Dict[str, Any]:
        """Поиск кандидатов по текстовому соответствию"""
        vacancy = state["vacancy"]
        search_query = state.get("search_query") or ""

        # Если запрос от LLM пустой, используем дефолтный
        if not search_query:
            search_query = f"{vacancy.title} {vacancy.description} {', '.join(vacancy.required_skills)}"

        candidates = []

        for employee in self.employees:
            # Создаем текстовое представление сотрудника для поиска
            employee_text = f"""
            {employee.name} {employee.position} {employee.department}
            Навыки: {', '.join(employee.skills)}
            Карьерные цели: {', '.join(employee.career_goals) if employee.career_goals else ''}
            Проект: {employee.current_project or ''}
            Курсы: {', '.join(employee.completed_courses) if employee.completed_courses else ''}
            """

            # Простой текстовый поиск по ключевым словам
            score = self._text_match_score(search_query.lower(), employee_text.lower())

            if score > 0.3:  # Порог схожести
                candidates.append(employee)

        # Если не нашли по поисковому запросу, пробуем более мягкий поиск
        if not candidates:
            candidates = self._fallback_search(vacancy)

        return {"candidates": candidates}

    def _text_match_score(self, query: str, text: str) -> float:
        """Оценка текстового соответствия"""
        query_words = set(re.findall(r'\w+', query))
        text_words = set(re.findall(r'\w+', text))

        if not query_words:
            return 0.0

        common_words = query_words.intersection(text_words)
        return len(common_words) / len(query_words)

    def _fallback_search(self, vacancy: InternalVacancy) -> List[EmployeeData]:
        """Резервный поиск если основной не дал результатов"""
        candidates = []

        for employee in self.employees:
            # Проверяем основные критерии
            has_any_required = any(
                any(skill.lower() in s.lower() for s in employee.skills)
                for skill in vacancy.required_skills
            )

            level_ok = self._check_level_match(employee.position, vacancy.level)
            department_ok = vacancy.cross_department or employee.department == vacancy.department
            mobility_ok = not vacancy.cross_department or employee.internal_mobility_interest

            if has_any_required and level_ok and department_ok and mobility_ok:
                candidates.append(employee)

        return candidates

    def filter_candidates(self, state: AgentState) -> Dict[str, Any]:
        """Более мягкая фильтрация кандидатов"""
        candidates = state.get("candidates", [])
        vacancy = state["vacancy"]

        filtered = []

        for candidate in candidates:
            # Мягкая проверка обязательных навыков - хотя бы 1 совпадение
            has_some_required = any(
                any(skill.lower() in s.lower() for s in candidate.skills)
                for skill in vacancy.required_skills
            )

            if not has_some_required:
                continue

            # Проверка интереса к мобильности
            if not candidate.internal_mobility_interest and vacancy.cross_department:
                continue

            # Проверка соответствия уровню (более мягкая)
            level_match = self._check_level_match(candidate.position, vacancy.level)

            if level_match:
                filtered.append(candidate)

        # Если после фильтрации нет кандидатов, возвращаем всех из поиска
        if not filtered and candidates:
            return {"filtered_candidates": candidates}

        return {"filtered_candidates": filtered}

    def _check_level_match(self, candidate_position: str, vacancy_level: str) -> bool:
        """Более мягкая проверка соответствия уровня"""
        level_mapping = {
            "junior": ["junior", "entry", "младший", "начальный"],
            "middle": ["middle", "средний", "разработчик", "engineer"],
            "senior": ["senior", "старший", "ведущий", "lead", "principal"],
            "lead": ["lead", "руководитель", "team lead", "менеджер", "head", "senior"]
        }

        candidate_level = candidate_position.lower()
        vacancy_level = vacancy_level.lower()

        # Если уровень вакансии неизвестен, считаем что подходит
        if vacancy_level not in level_mapping:
            return True

        # Проверяем соответствие
        return any(level in candidate_level for level in level_mapping[vacancy_level])

    def rank_candidates(self, state: AgentState) -> Dict[str, Any]:
        """Ранжирование кандидатов с улучшенной логикой"""
        candidates = state.get("filtered_candidates", [])
        vacancy = state["vacancy"]

        ranked = []

        for candidate in candidates:
            score = self._calculate_match_score(candidate, vacancy)
            ranked.append({
                "candidate": candidate,
                "score": score,
                "match_details": self._get_match_details(candidate, vacancy)
            })

        # Сортировка по убыванию score
        ranked.sort(key=lambda x: x["score"], reverse=True)

        return {"ranked_candidates": ranked}

    def _calculate_match_score(self, candidate: EmployeeData, vacancy: InternalVacancy) -> float:
        """Улучшенное вычисление оценки соответствия"""
        score = 0.0

        # Навыки (40%)
        skill_score = self._calculate_skill_score(candidate.skills, vacancy)
        score += skill_score * 0.4

        # Опыт и уровень (20%)
        level_score = self._calculate_level_score(candidate.position, vacancy.level)
        score += level_score * 0.2

        # Карьерные цели (15%)
        career_goal_score = self._calculate_career_goal_score(candidate, vacancy)
        score += career_goal_score * 0.15

        # Департамент и мобильность (15%)
        department_score = self._calculate_department_score(candidate, vacancy)
        score += department_score * 0.15

        # Дополнительные факторы (10%)
        additional_score = self._calculate_additional_score(candidate, vacancy)
        score += additional_score * 0.1

        return round(min(score, 1.0), 2)

    def _calculate_skill_score(self, candidate_skills: List[str], vacancy: InternalVacancy) -> float:
        """Оценка навыков (более мягкая)"""
        if not vacancy.required_skills:
            return 1.0

        required_match = sum(1 for skill in vacancy.required_skills
                           if any(skill.lower() in s.lower() for s in candidate_skills))
        preferred_match = sum(1 for skill in vacancy.preferred_skills
                            if any(skill.lower() in s.lower() for s in candidate_skills))

        required_score = required_match / len(vacancy.required_skills)
        preferred_score = preferred_match / max(len(vacancy.preferred_skills), 1)

        return (required_score * 0.6) + (preferred_score * 0.4)

    def _calculate_level_score(self, candidate_position: str, vacancy_level: str) -> float:
        """Оценка уровня"""
        if self._check_level_match(candidate_position, vacancy_level):
            return 1.0
        return 0.3  # Частичное соответствие

    def _calculate_department_score(self, candidate: EmployeeData, vacancy: InternalVacancy) -> float:
        """Оценка соответствия департаменту"""
        if vacancy.cross_department:
            return 1.0  # Кросс-департаментная вакансия

        if candidate.department == vacancy.department:
            return 1.0

        if (candidate.preferred_departments and
            vacancy.department in candidate.preferred_departments):
            return 0.8

        return 0.3

    def _calculate_career_goal_score(self, candidate: EmployeeData, vacancy: InternalVacancy) -> float:
        """Оценка карьерных целей"""
        if not candidate.career_goals:
            return 0.5

        goal_keywords = [goal.lower() for goal in candidate.career_goals]
        vacancy_keywords = [
            vacancy.title.lower(),
            vacancy.department.lower(),
            *[skill.lower() for skill in vacancy.required_skills]
        ]

        matches = sum(1 for keyword in vacancy_keywords
                     if any(keyword in goal for goal in goal_keywords))

        return min(1.0, matches / 2)  # Максимум 1.0 за 2+ совпадения

    def _calculate_additional_score(self, candidate: EmployeeData, vacancy: InternalVacancy) -> float:
        """Дополнительные факторы"""
        score = 0.0

        # Интерес к мобильности
        if candidate.internal_mobility_interest:
            score += 0.4

        # Пройденные релевантные курсы
        if candidate.completed_courses:
            relevant_courses = sum(1 for course in candidate.completed_courses
                                 if any(skill.lower() in course.lower()
                                       for skill in vacancy.required_skills))
            score += min(0.3, relevant_courses * 0.15)

        # Соответствие предпочтительным департаментам
        if (candidate.preferred_departments and
            vacancy.department in candidate.preferred_departments):
            score += 0.3

        return min(score, 1.0)

    def _get_match_details(self, candidate: EmployeeData, vacancy: InternalVacancy) -> Dict[str, Any]:
        """Детали соответствия"""
        return {
            "skills_match": self._calculate_skill_score(candidate.skills, vacancy),
            "level_match": self._calculate_level_score(candidate.position, vacancy.level),
            "career_goals_match": self._calculate_career_goal_score(candidate, vacancy),
            "department_match": self._calculate_department_score(candidate, vacancy),
            "additional_factors": self._calculate_additional_score(candidate, vacancy)
        }

    def generate_recommendation(self, state: AgentState) -> Dict[str, Any]:
        """Генерация финальной рекомендации"""
        ranked_candidates = state.get("ranked_candidates", [])
        vacancy = state["vacancy"]

        if not ranked_candidates:
            # Пробуем найти хотя бы кого-то с минимальными требованиями
            fallback_candidates = self._find_fallback_candidates(vacancy)
            if fallback_candidates:
                return self._generate_fallback_recommendation(fallback_candidates, vacancy)
            return {"final_recommendation": "К сожалению, подходящих кандидатов не найдено. Рекомендуется рассмотреть внешний поиск."}

        top_candidates = ranked_candidates[:5]  # Берем топ-5 вместо топ-3

        # Формируем рекомендацию
        recommendation = self._format_recommendation(top_candidates, vacancy)

        return {"final_recommendation": recommendation}

    def _find_fallback_candidates(self, vacancy: InternalVacancy) -> List[EmployeeData]:
        """Поиск кандидатов с минимальными требованиями"""
        candidates = []

        for employee in self.employees:
            # Минимальные требования: хотя бы 1 навык и интерес к мобильности
            has_any_skill = any(
                any(skill.lower() in s.lower() for s in employee.skills)
                for skill in vacancy.required_skills
            )

            mobility_ok = not vacancy.cross_department or employee.internal_mobility_interest

            if has_any_skill and mobility_ok:
                candidates.append(employee)

        return candidates

    def _generate_fallback_recommendation(self, candidates: List[EmployeeData], vacancy: InternalVacancy) -> Dict[str, Any]:
        """Рекомендация для кандидатов с минимальным соответствием"""
        recommendation = f"""
        Вакансия: {vacancy.title}
        Департамент: {vacancy.department}

        ВНИМАНИЕ: Полностью соответствующих кандидатов не найдено.

        Кандидаты с частичным соответствием ({len(candidates)} человек):
        """

        for i, candidate in enumerate(candidates[:3], 1):
            matching_skills = [
                skill for skill in candidate.skills
                if any(req_skill.lower() in skill.lower() for req_skill in vacancy.required_skills)
            ]

            recommendation += f"""
            {i}. {candidate.name} ({candidate.position})
            - Совпадающие навыки: {', '.join(matching_skills[:3])}
            - Департамент: {candidate.department}
            - Готовность к мобильности: {'Да' if candidate.internal_mobility_interest else 'Нет'}
            """

        recommendation += """

        Рекомендация: рассмотреть этих кандидатов для обучения или рассмотреть внешний поиск.
        """

        return {"final_recommendation": recommendation}

    def _format_recommendation(self, candidates: List[Dict[str, Any]], vacancy: InternalVacancy) -> str:
        """Форматирование рекомендации"""
        recommendation = f"""
        Рекомендации по вакансии: {vacancy.title}
        Департамент: {vacancy.department}
        Менеджер: {vacancy.manager}

        Найдено кандидатов: {len(candidates)}

        ТОП-кандидаты:
        """

        for i, candidate_data in enumerate(candidates, 1):
            candidate = candidate_data["candidate"]
            score = candidate_data["score"]

            recommendation += f"""
            {i}. {candidate.name} ({candidate.position}, {candidate.department})
            Общая оценка: {score}/1.0

            Сильные стороны:
            - Навыки: {', '.join([s for s in candidate.skills if any(req.lower() in s.lower() for req in vacancy.required_skills)][:5])}
            - Опыт: {candidate.current_project or 'Не указан'}
            - Карьерные цели: {', '.join(candidate.career_goals[:2]) if candidate.career_goals else 'Не указаны'}
            """

        return recommendation

    def _build_graph(self) -> CompiledStateGraph:
        """Построение графа агента"""
        workflow = StateGraph(AgentState)

        # Добавление узлов
        workflow.add_node("analyze_vacancy", self.analyze_vacancy)
        workflow.add_node("search_candidates", self.search_candidates)
        workflow.add_node("filter_candidates", self.filter_candidates)
        workflow.add_node("rank_candidates", self.rank_candidates)
        workflow.add_node("generate_recommendation", self.generate_recommendation)

        # Определение edges
        workflow.set_entry_point("analyze_vacancy")
        workflow.add_edge("analyze_vacancy", "search_candidates")
        workflow.add_edge("search_candidates", "filter_candidates")
        workflow.add_edge("filter_candidates", "rank_candidates")
        workflow.add_edge("rank_candidates", "generate_recommendation")
        workflow.add_edge("generate_recommendation", END)

        return workflow.compile()

    def search_for_vacancy(self, vacancy: InternalVacancy) -> str:
        """Запуск поиска для вакансии"""
        # ИЗМЕНЕНО: Создаем состояние как TypedDict
        initial_state: AgentState = {
            "vacancy": vacancy,
            "candidates": [],
            "filtered_candidates": [],
            "ranked_candidates": [],
            "final_recommendation": None,
            "search_criteria": None,
            "search_query": None
        }

        result = self.graph.invoke(initial_state)
        return result["final_recommendation"]
