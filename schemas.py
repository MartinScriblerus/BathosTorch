from pydantic import BaseModel, Field

class UserCreate(BaseModel):
    name: str

class PostCreate(BaseModel):
    author_id: int
    text: str | None = None
    likes: int = Field(default=0, ge=0)

class UserUpdate(BaseModel):
    name: str | None = None

class PostUpdate(BaseModel):
    text: str | None = None
    likes: int | None = Field(default=0, ge=0)


    