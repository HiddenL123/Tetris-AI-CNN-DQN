"""Immutable 10-column packed occupancy for hypothetical search states.

The native ABI consumes 16-bit row masks directly. An immutable byte backing
permits hold branches and shallow clones to share the board until a lock or
garbage insertion replaces it. Dense materialization is only a compatibility
fallback; the live simulator retains its ordinary mutable board lists.
"""
import numpy as np

_BITS=(1<<np.arange(10,dtype=np.uint16))


class PackedBoard:
    __slots__=('_data','_rows')

    def __init__(self,data):
        data=bytes(data)
        if len(data)%2 or not 4<=len(data)//2<=60:
            raise ValueError('Invalid packed board height')
        rows=np.frombuffer(data,dtype=np.uint16)
        if np.any(rows>1023):raise ValueError('Invalid packed row mask')
        self._data=data
        self._rows=rows

    @classmethod
    def from_rows(cls,rows):
        a=np.asarray(rows)
        if a.ndim!=1 or np.any((a<0)|(a>1023)) or not np.issubdtype(a.dtype,np.integer):
            raise ValueError('Expected a one-dimensional integer row-mask array')
        return cls(a.astype(np.uint16,copy=False).tobytes())

    @classmethod
    def from_dense(cls,board):
        a=np.asarray(board)
        if a.ndim!=2 or a.shape[1]!=10 or not 4<=len(a)<=60 or np.any((a!=0)&(a!=1)):
            raise ValueError('Packed boards require binary occupancy')
        return cls.from_rows((a.astype(np.uint16)*_BITS).sum(axis=1,dtype=np.uint16))

    @property
    def rows(self):
        return self._rows

    @property
    def data(self):
        return self._data

    def __len__(self):
        return len(self._rows)

    def __copy__(self):
        return self

    def __deepcopy__(self,memo):
        return self

    def __reduce__(self):
        return type(self),(self._data,)

    def __array__(self,dtype=None,copy=None):
        a=((self._rows[:,None]&_BITS)!=0).astype(np.uint8)
        return a if dtype is None else a.astype(dtype,copy=False)

    def __getitem__(self,index):
        if isinstance(index,slice):
            return ((self._rows[index,None]&_BITS)!=0).astype(np.uint8).tolist()
        mask=int(self._rows[index])
        return [(mask>>x)&1 for x in range(10)]

    def __iter__(self):
        for row in self._rows:
            mask=int(row)
            yield [(mask>>x)&1 for x in range(10)]

    def valid(self,piece,pos):
        px,py=pos
        for dx,dy in piece:
            x,y=px+dx,py+dy
            if not (0<=x<10 and 0<=y<len(self)) or int(self._rows[y])&(1<<x):
                return False
        return True
