"""JWT authentication; live roles and account state are read from the database."""
import re
import uuid
from datetime import datetime, timedelta, timezone
import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError,VerificationError,InvalidHashError

ISSUER="quant-research-local"; AUDIENCE="quant-research-api"
HASHER=PasswordHasher(time_cost=3,memory_cost=65536,parallelism=2)
# Avoid fast user enumeration through absent-password hashing.
DUMMY=HASHER.hash("dummy-"+uuid.uuid4().hex)

def password_hash(username,password):
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,40}",username):
        raise ValueError("Username must be 3..40 safe characters")
    if not isinstance(password,str) or not 12<=len(password)<=128:
        raise ValueError("Password must be 12..128 characters")
    return HASHER.hash(password)

def authenticate(store,username,password):
    user=store.user(username)
    try:
        ok=HASHER.verify(user["password_hash"] if user else DUMMY,password)
    except (VerifyMismatchError,VerificationError,InvalidHashError):
        ok=False
    if not ok or not user or not user["active"]: return None
    return user

class Tokens:
    def __init__(self,key,minutes=30):
        if not isinstance(key,str) or len(key.encode())<32:
            raise ValueError("QUANT_JWT_SECRET requires >=32 bytes of random secret")
        self.key,self.minutes=key,minutes
    def issue(self,user):
        stamp=datetime.now(timezone.utc)
        return jwt.encode({"sub":user["id"],"ver":user["token_version"],"iat":stamp,
                           "exp":stamp+timedelta(minutes=self.minutes),"iss":ISSUER,"aud":AUDIENCE,
                           "jti":uuid.uuid4().hex},self.key,algorithm="HS256")
    def resolve(self,token,store):
        try:
            claims=jwt.decode(token,self.key,algorithms=["HS256"],issuer=ISSUER,audience=AUDIENCE,
                              options={"require":["exp","iat","sub","iss","aud","jti","ver"]})
            user=store.user_id(claims["sub"])
            if not user or not user["active"] or user["token_version"]!=claims["ver"]:
                return None
            return user
        except (jwt.PyJWTError,TypeError,ValueError):
            return None
