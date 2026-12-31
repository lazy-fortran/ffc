! With an argument it writes lines of many lengths, two of them longer than a buffer, and the last one without its end. Without one
! it reads them
program standard_units
  implicit none
  integer, parameter :: lines = 3000
  character(len=:), allocatable :: wanted
  character(len=300000) :: text
  integer :: i, n, status
  if (command_argument_count() > 0) then
    do i = 1, lines - 1
      print '(a)', line_of(i)
    end do
    write (*, '(a)', advance='no') line_of(lines)
  else
    do i = 1, lines - 1
      wanted = line_of(i)
      read (*, '(a)', advance='no', size=n, iostat=status) text
      if (.not. is_iostat_eor(status)) error stop 'no end of a line'
      if (n /= len(wanted)) error stop 'length of a line'
      if (text(:n) /= wanted) error stop 'text of a line'
    end do
    read (*, '(a)') text
    if (text /= line_of(lines)) error stop 'text of the last line'
    read (*, '(a)', iostat=status) text
    if (.not. is_iostat_end(status)) error stop 'too much'
  end if

contains

  function line_of(i) result(line)
    integer, intent(in) :: i
    character(len=:), allocatable :: line
    integer :: length, k
    length = modulo(i*37, 101)
    if (i == 700) length = 70000
    if (i == 1500) length = 262144
    if (i == lines) length = 12
    allocate (character(len=length) :: line)
    do k = 1, length
      line(k:k) = achar(33 + modulo(i + k*k, 94))
    end do
  end function line_of

end program standard_units
