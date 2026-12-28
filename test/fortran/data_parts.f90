!$fo language(gnu)
program t
  byte :: b
  integer :: a(3,3), i, v(4)
  integer :: p(2:4,0:3)
  data a(1,:) /1,2,3/, a(2,1:3) /4,5,6/, a(3,[3,1]) /9,7/, a(3,2) /8/
  data p(2:4,0:2) /9*5/, p(2:4,3) /3*6/
  data v([4,2]) /40,20/, v(1:3:2) /10,30/
  b = 127
  print *, b, kind(b)
  print *, a
  print *, p
  print *, v
end program
