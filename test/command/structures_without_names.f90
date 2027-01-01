program structures_without_names
  implicit none
  integer :: i
  structure /
    integer first
  end structure
  structure //
    integer second
  end structure
  structure /2/
    integer third
  end structure
  i = 'a' +
end program structures_without_names
