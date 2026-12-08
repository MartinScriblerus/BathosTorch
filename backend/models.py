from sqlalchemy import Column, Integer, String, ForeignKey, TIMESTAMP, func
from database import Base

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)

class Post(Base):
    __tablename__ = "posts"
    id = Column(Integer, primary_key=True)
    author_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    text = Column(String, nullable=False)
    created_at = Column(TIMESTAMP, server_default=func.now())
    likes = Column(Integer, default=0)