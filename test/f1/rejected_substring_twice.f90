program p
  implicit none
  character(len=5) :: s
  s = 'abcde'
  s = s(2:4)(1:2)
end program p
