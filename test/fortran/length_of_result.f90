program length_of_result          ! the interface names a length, and the functions take the length of their caller
  implicit none
  interface
    function first() result(text)
      character(len=10) :: text
    end function first
    function second() result(text)
      character(len=10) :: text
    end function second
  end interface
  if (first()//'|' /= 'one 10    |') stop 1
  if (second()//'|' /= 'two 10    |') stop 2
  print '(a)', 'right'
end program length_of_result

function first() result(text)
  implicit none
  character(len=*) :: text, second
  write (text, '(a, i0)') 'one ', len(text)
  return
entry second() result(text)
  write (text, '(a, i0)') 'two ', len(text)
end function first
