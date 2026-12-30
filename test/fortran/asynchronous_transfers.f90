! Transfers have numbers, WAIT and CLOSE tell of an error that nobody asked for, and INQUIRE leaves the number as it is
program asynchronous_transfers
  implicit none
  integer :: status, first, second, x
  logical :: is_pending
  character(len=80) :: message
  open (10, status='scratch', asynchronous='yes')
  write (10, *, asynchronous='yes', id=first) 1
  write (10, *, asynchronous='yes', id=second) 2
  print *, first, second
  inquire (10, id=second, pending=is_pending)
  print *, second
  wait (10, id=7, iostat=status, iomsg=message)
  print *, status, trim(message)
  wait (10, id=second, iostat=status)
  print *, status
  wait (10, id=first, iostat=status, iomsg=message)
  print *, status, trim(message)
  wait (10)
  close (10)
  open (11, status='scratch', asynchronous='yes')
  write (11, '(a)') 'word'
  rewind (11)
  read (11, *, asynchronous='yes') x
  wait (11, iostat=status, iomsg=message)
  print *, status, trim(message)
end program asynchronous_transfers
