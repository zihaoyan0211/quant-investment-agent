"""Bounded Redis notification list; loss/duplicates do not lose or duplicate DB jobs."""
import redis

class WakeQueue:
    def __init__(self,url,namespace="quant:research:m10"):
        self.client=redis.Redis.from_url(url,socket_connect_timeout=2,socket_timeout=3)
        self.key=namespace+":wake"
    def notify(self):
        try:
            with self.client.pipeline(transaction=True) as p:
                p.lpush(self.key,"wake");p.ltrim(self.key,0,255);p.execute()
            return True
        except redis.RedisError:return False
    def wait(self,seconds=1):
        try:self.client.brpop(self.key,timeout=seconds)
        except redis.RedisError:
            import time;time.sleep(seconds)
    def ping(self):
        try:return bool(self.client.ping())
        except redis.RedisError:return False
