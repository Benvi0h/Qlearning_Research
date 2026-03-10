from __future__ import annotations
from enum import Enum


class DNNDataclassRegistry():
    ddn_dataclass_registry : dict[Enum, type] = {}
    
    @classmethod
    def register(cls, name : Enum):
        def decorator(input_class : type) -> type:
            cls.ddn_dataclass_registry[name] = input_class 
            return input_class
        
        return decorator
        

    @classmethod
    def get(cls, name : Enum) -> type:
       return cls.ddn_dataclass_registry[name] 
