import scipy.io as sio
import numpy as np
m = sio.loadmat('DREAMER.mat', squeeze_me=True)
print('top keys:', [k for k in m.keys() if not k.startswith('__')])
D = m['DREAMER']
print('D type', type(D), 'shape', getattr(D,'shape',None), 'dtype.names', getattr(D,'dtype',None).names)
if isinstance(D, np.ndarray) and D.size==1:
    el = D.item()
    print('\nEl type', type(el), 'dtype.names', getattr(el,'dtype',None).names)
    for fld in el.dtype.names:
        arr = el[fld]
        print('\nFIELD:', fld, '-> type', type(arr), 'shape', getattr(np.array(arr),'shape',None))
        # if arr is ndarray and its elements have dtype.names, show inner names for first element
        try:
            if isinstance(arr, np.ndarray) and arr.size>0:
                a0 = arr[0]
                print(' first element type', type(a0), 'dtype.names', getattr(a0, 'dtype', None).names)
        except Exception as e:
            print(' inner inspection failed:', e)
else:
    print('D is not a 1-element array; show repr slice:')
    print(str(D)[:1000])
print('\nDone')