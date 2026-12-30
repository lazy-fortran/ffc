c Fixed form without the blanks: names that begin like a statement, names of constructs, types of functions
      program words_without_blanks
      implicitnone
      byte half, bytes(2)
      external half
      integer functionx(3), i
      functionx = 7
      functionx(2) = 8
      bytes(1) = half(10)
      bytes(2) = 3
      do10i = 1, 2
      outer: if (i .eq. 1) then
         bytes(1) = bytes(1) + 1
      elseif (i .eq. 2) thenouter
         bytes(1) = bytes(1) + 10
      elseouter
         bytes(1) = 0
      endifouter
10    continue
      doconcurrent(i = 1:3)
         functionx(i) = functionx(i) + i
      enddo
      callranks(functionx)
      print *, bytes, functionx, functiony(2)
      write(*, 20) 1
 20   format('one '
     &       'two' ' three' 'four ', i0, ' don''t')
      contains
      integerfunctionfunctiony(n)
      integer n
      functiony = n + 1
      endfunctionfunctiony
      subroutineranks(x)
      integer x(..)
      selectrank (x)
      rank(1)
         x(1) = 100
      rankdefault
         stop1
      endselect
      endsubroutine
      end
      bytefunctionhalf(n)
      integer n
      half = n/2
      end
