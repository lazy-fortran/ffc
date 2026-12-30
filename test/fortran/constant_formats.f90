! Formats that are constant expressions, not only literals
program constant_formats
  implicit none
  character(len=*), parameter :: start = '(1x, ', number = 'f8.3', list(2) = ['(i5)  ', '(i0.3)']
  print start//number//', a)', 2.5, ' behind'
  print list(2), 7
  print '('//repeat('i3, ', 2)//'i3)', 1, 2, 3
  write (*, trim('(g0, 1x, g0)   ')) 1.5, .true.
end program constant_formats
