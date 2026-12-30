! What flush writes can be read at once at the other end, and is written once
program named_pipe
  implicit none
  integer :: writer, reader, i, value
  character(len=5) :: word
  open (newunit=writer, file='pipe', status='old')
  open (newunit=reader, file='pipe', status='old', action='read')
  do i = 1, 3
    write (writer, '(a,i4)') 'count', 10*i
    flush (writer)
    read (reader, '(a5,i4)') word, value
    if (word /= 'count' .or. value /= 10*i) error stop 1
  end do
end program named_pipe
