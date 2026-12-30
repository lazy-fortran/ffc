program p
  use missing, only: newline
  character(len=:), allocatable :: t
  t = 'a'//newline
end program p
