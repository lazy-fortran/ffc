!$fo language(gnu)
program t
  integer :: i
  i = 0
  call check_if(i)
  print *, i
contains
  subroutine check_if(i)
    integer :: i
    goto 10
    if (i > 0) goto 40
    if (i < 0) then
       goto 40
10  end if
    print *, 'a'
    if (i == 0) then
       i = i+1
       goto 20
       goto 40
20  end if
    print *, 'b'
    if (i == 1) then
       i = i+1
       if (i == 2) then
          goto 30
       end if
       goto 40
30  end if
    return
40  i = -1
  end subroutine check_if
end program
