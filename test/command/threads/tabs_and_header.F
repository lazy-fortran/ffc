#include "omp_lib.h"
      INTEGER B
      B = 1
!$	B = B + 2
!$   &* 10
      IF (B .NE. 21) STOP 1
      IF (OMP_GET_MAX_THREADS() .NE. 4) STOP 2
      PRINT *, 5
      END
