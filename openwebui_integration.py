from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import json

# Импортируем ваши агенты
from EmployyeSearch_wf import EmployeeSearchAgent, InternalVacancy, EmployeeData
from HR_Career import MultiAgentOrchestrator

app = FastAPI(title="HR Agent Orchestrator", version="1.0.0")

# Настройка CORS для Open WebUI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Глобальные переменные
orchestrator = None
employees_data = []

class ChatRequest(BaseModel):
    message: str
    employee_data: Optional[Dict[str, Any]] = None
    vacancy_data: Optional[Dict[str, Any]] = None

class ChatResponse(BaseModel):
    response: str
    type: str

def initialize_agents():
    """Инициализация агентов с тестовыми данными"""
    global orchestrator, employees_data

    # Тестовые данные сотрудников
    employees_data = [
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
            name="Мария Сидорова",
            position="Backend Developer",
            skills=["Java", "Spring", "SQL"],
            department="Engineering",
            career_goals=["Tech Lead"],
            internal_mobility_interest=False
        )
    ]

    # Инициализируем оркестратор
    orchestrator = UnifiedAgentOrchestrator(employees_data)
    print("✅ Агенты инициализированы")

class UnifiedAgentOrchestrator:
    def __init__(self, employees_data: List[EmployeeData]):
        self.search_agent = EmployeeSearchAgent(employees_data, "sk-qni-rrXVfauvuZJU-ibZnA")
        self.career_agent = MultiAgentOrchestrator()

    def process_query(self, query: str, employee_data: Optional[EmployeeData] = None,
                     vacancy_data: Optional[InternalVacancy] = None) -> str:
        """Упрощенная обработка запроса"""
        try:
            if vacancy_data:
                # Поиск сотрудников для вакансии
                result = self.search_agent.search_for_vacancy(vacancy_data)
                return result
            else:
                # Развитие карьеры
                career_employee = EmployeeData(
                    id=employee_data.id,
                    name=employee_data.name,
                    position=employee_data.position,
                    skills=employee_data.skills,
                    department=employee_data.department,
                    career_goals=employee_data.career_goals or [],
                    internal_mobility_interest=employee_data.internal_mobility_interest,
                    current_project=employee_data.current_project,
                    preferred_departments=employee_data.preferred_departments or [],
                    completed_courses=employee_data.completed_courses or []
                )

                # Создаем состояние для career агента
                initial_state = {
                    "messages": [{"role": "user", "content": query}],
                    "employee_data": career_employee,
                    "current_query": query,
                    "context": {},
                    "current_agent": "",
                    "next_step": "route_request",
                    "agent_results": {}
                }

                result = self.career_agent.workflow.invoke(initial_state)
                return result["messages"][-1].content

        except Exception as e:
            return f"Ошибка обработки: {str(e)}"

@app.on_event("startup")
async def startup_event():
    initialize_agents()

@app.get("/")
async def root():
    return {"message": "HR Agent Orchestrator API"}

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        employee_obj = None
        vacancy_obj = None

        if request.employee_data:
            employee_obj = EmployeeData(**request.employee_data)

        if request.vacancy_data:
            vacancy_obj = InternalVacancy(**request.vacancy_data)

        result = orchestrator.process_query(
            request.message,
            employee_obj,
            vacancy_obj
        )

        response_type = "career_development"
        if request.vacancy_data:
            response_type = "employee_search"

        return ChatResponse(response=result, type=response_type)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/employees")
async def get_employees():
    return {"employees": [emp.dict() for emp in employees_data]}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
