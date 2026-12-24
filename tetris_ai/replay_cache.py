"""Optional bounded cache of decoded immutable replay; callers still verify SHA-256."""
from collections import OrderedDict
import sys


def memory_size(value):
    if hasattr(value,'nbytes'):return value.nbytes+sys.getsizeof(value)
    if isinstance(value,(tuple,list)):return sys.getsizeof(value)+sum(memory_size(x) for x in value)
    if isinstance(value,dict):return sys.getsizeof(value)+sum(memory_size(k)+memory_size(v) for k,v in value.items())
    return sys.getsizeof(value)


class ReplayCache:
    def __init__(self,megabytes=0):
        if megabytes<0:raise ValueError('Negative cache budget')
        self.limit=int(megabytes*1024*1024)
        self.bytes=0
        self.items=OrderedDict()

    def get(self,key,loader):
        if key in self.items:
            value,size=self.items.pop(key)
            self.items[key]=(value,size)
            return value
        value=loader()
        if self.limit:
            size=memory_size(value)
            if size<=self.limit:
                while self.bytes+size>self.limit:
                    _,(_,old)=self.items.popitem(last=False)
                    self.bytes-=old
                self.items[key]=(value,size)
                self.bytes+=size
        return value
