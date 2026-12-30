C     Words of directives that go on in the next line
      INTEGER I, J, TOTAL
C$OMP THREAD! COMMENT
C$OMP+PRIVATE (J)
      SAVE J
      TOTAL = 0
c$omp par
c$omp+allel do
c$omp+reduction (+:
c$omp+ total) private
c$omp+(i)
      DO 10 I = 1, 5
      J = I
   10 TOTAL = TOTAL + J
c$omp	parallel
*$OMP+DO PRIVATE(I)
      DO 20 I = 1, 5
   20 J = 1
      PRINT *, TOTAL
      END
