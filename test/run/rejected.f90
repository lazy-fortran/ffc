!> Programs that ffc cannot translate end with status 1 and the message in .expected
program test_rejected
  use test_tools
  implicit none
  character(len=:), allocatable :: names, name, wanted
  integer :: status, count
  call begin('rejected')
  call build_hosts('fortran_to_a2')
  call step('list of the programs', 'ls test/rejected/*.f90 > $work/names')
  names = content(work//'/names')
  count = 0
  do while (len(names) > 0)
    name = first_line(names)
    wanted = content(name(:len(name) - 4)//'.expected')
    wanted = first_line(wanted)
    status = status_of('cat '//name//' $build/library.x86_64 | $build/host-fortran_to_a2 > /dev/null 2> $work/messages')
    if (status /= 1 .or. index(content(work//'/messages'), wanted) == 0) &
      call fail(name//': status '//number_text(status)//', '//content(work//'/messages'))
    count = count + 1
  end do
  if (count == 0) call fail('no rejected programs')
  print '(a,i0,a)', 'rejected: ', count, ' programs get their message'
end program test_rejected
